use std::{env, fs, process::ExitCode, time::Instant};

use coker_bytecode::bind_module;
use coker_runtime::ModuleBuilder;
use rkyv::util::AlignedVec;

#[repr(C, align(16))]
struct WorkspaceBlock([u8; 16]);

fn usage() -> &'static str {
    "usage: coker-bytecode-profiler <artifact.coker> <inputs.json> [iterations]\n\
     inputs.json must be a JSON array of input float arrays in source order"
}

fn inspect_qp_metadata(
    archive: &coker_bytecode::ArchivedBytecodeModule,
) -> Result<Vec<(u32, u32)>, String> {
    let workspace_bytes = archive.workspace.byte_len.to_native();
    let workspace_alignment = archive.workspace.alignment.to_native() as u32;
    let mut metadata = Vec::new();
    for (_, program) in archive.programs() {
        for layer in program.intermediate_layers() {
            let coker_bytecode::ArchivedLayer::Qp(qp) = layer else {
                continue;
            };
            let state = (
                qp.state_region.byte_offset.to_native(),
                qp.state_region.byte_len.to_native(),
            );
            let arena = (
                qp.solver_region.byte_offset.to_native(),
                qp.solver_region.byte_len.to_native(),
            );
            for (name, (offset, length)) in [("state", state), ("arena", arena)] {
                let end = offset
                    .checked_add(length)
                    .ok_or_else(|| format!("{name} region overflows"))?;
                if end > workspace_bytes || offset % workspace_alignment != 0 {
                    return Err(format!("{name} region is outside or misaligned"));
                }
            }
            metadata.push((state.1, arena.1));
        }
    }
    Ok(metadata)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            eprintln!("{}", usage());
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let artifact_path = args
        .next()
        .ok_or_else(|| "missing artifact path".to_owned())?;
    let inputs_path = args
        .next()
        .ok_or_else(|| "missing inputs path".to_owned())?;
    let iterations = args
        .next()
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| "iterations must be a positive integer".to_owned())
        })
        .transpose()?
        .unwrap_or(100);
    if iterations == 0 || args.next().is_some() {
        return Err("iterations must be positive and only three arguments are accepted".into());
    }

    let encoded = fs::read(artifact_path).map_err(|error| error.to_string())?;
    let mut bytes = AlignedVec::<16>::with_capacity(encoded.len());
    bytes.extend_from_slice(&encoded);
    let inputs: Vec<Vec<f32>> =
        serde_json::from_slice(&fs::read(inputs_path).map_err(|error| error.to_string())?)
            .map_err(|error| format!("invalid inputs JSON: {error}"))?;
    let archive = unsafe { bind_module(&bytes) };
    let qp_metadata = inspect_qp_metadata(archive)?;
    println!(
        "workspace_alignment={}",
        archive.workspace.alignment.to_native()
    );
    println!("private_qp_count={}", qp_metadata.len());
    for (index, (state, arena)) in qp_metadata.iter().enumerate() {
        println!("private_qp[{index}].state_bytes={state}");
        println!("private_qp[{index}].arena_bytes={arena}");
    }
    let entry = archive
        .entry_program()
        .ok_or_else(|| "artifact has no entry program".to_owned())?;
    if inputs.len() != entry.input_specs().len() {
        return Err(format!(
            "input count mismatch: artifact expects {}, JSON provides {}",
            entry.input_specs().len(),
            inputs.len()
        ));
    }

    let mut flat_input = Vec::new();
    for (index, (input, spec)) in inputs.iter().zip(entry.input_specs()).enumerate() {
        let expected = spec.length.to_native() as usize;
        if input.len() != expected {
            return Err(format!(
                "input {index} length mismatch: expected {expected}, got {}",
                input.len()
            ));
        }
        flat_input.extend_from_slice(input);
    }
    let output_len = entry
        .output_specs()
        .iter()
        .map(|spec| spec.length.to_native() as usize)
        .sum();
    let workspace_bytes = archive.workspace.byte_len.to_native() as usize;
    let mut workspace = (0..workspace_bytes.div_ceil(16).max(1))
        .map(|_| WorkspaceBlock([0; 16]))
        .collect::<Vec<_>>();
    let mut output = vec![0.0; output_len];

    let workspace = unsafe {
        std::slice::from_raw_parts_mut(workspace.as_mut_ptr().cast::<u8>(), workspace_bytes)
    };
    let mut module = unsafe {
        ModuleBuilder::from_bytes(&bytes)
            .bind_workspace(workspace)
            .build()
    }
    .map_err(|error| error.to_string())?;

    module
        .execute(&flat_input, &mut output)
        .map_err(|error| error.to_string())?;
    let clock_origin = Instant::now();
    let mut clock = || clock_origin.elapsed().as_nanos() as u64;
    let measured_started = Instant::now();
    let mut totals = coker_runtime::ExecutionProfile::default();
    for _ in 0..iterations {
        let profile = module
            .execute_profiled(&flat_input, &mut output, &mut clock)
            .map_err(|error| error.to_string())?;
        totals.ordinary_layers += profile.ordinary_layers;
        totals.qp_numeric_update += profile.qp_numeric_update;
        totals.qp_solve += profile.qp_solve;
        totals.output_materialization += profile.output_materialization;
        if totals.layers == coker_runtime::LayerHistogram::default() {
            totals.layers = profile.layers;
        }
    }
    let elapsed = measured_started.elapsed();
    let per_execution = elapsed.as_secs_f64() * 1_000_000.0 / iterations as f64;
    println!("artifact_bytes={}", bytes.len());
    println!("workspace_bytes={workspace_bytes}");
    println!("input_scalars={}", flat_input.len());
    println!("output_scalars={output_len}");
    println!("layers.total={}", totals.layers.total());
    println!("layers.bilinear={}", totals.layers.bilinear);
    println!(
        "layers.residual_bilinear={}",
        totals.layers.residual_bilinear
    );
    println!("layers.gather={}", totals.layers.gather);
    println!("layers.generic={}", totals.layers.generic);
    println!("layers.case={}", totals.layers.case_layer);
    println!("layers.evaluate={}", totals.layers.evaluate);
    println!("layers.qp={}", totals.layers.qp);
    println!("iterations={iterations}");
    println!("elapsed_us={}", elapsed.as_micros());
    println!("per_execution_us={per_execution:.3}");
    println!("profile.ordinary_ticks={}", totals.ordinary_layers);
    println!(
        "profile.qp_numeric_update_ticks={}",
        totals.qp_numeric_update
    );
    println!("profile.qp_solve_ticks={}", totals.qp_solve);
    println!(
        "profile.output_materialization_ticks={}",
        totals.output_materialization
    );
    Ok(())
}
