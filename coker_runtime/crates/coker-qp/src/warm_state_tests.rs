use crate::{
    analyze_upper, CanonicalQpProblem, CscMatrix, CscPattern, KktPlan, LdlSymbolic, QpSolveStatus,
    Solver, StaticPreconditioner, Workspace,
};

// Both constraints are active, so the solution has nonzero equality AND
// inequality multipliers: x = [1, 2], y = [-4, 6], z = [6].
fn with_solver(
    preconditioner: Option<StaticPreconditioner<'static>>,
    run: impl FnOnce(&mut Solver<'_>, &mut Workspace<'_>),
) {
    let problem = CanonicalQpProblem {
        hessian: CscMatrix::new(CscPattern::new(2, 2, &[0, 1, 2], &[0, 1]), &[2.0, 2.0]),
        linear: &[2.0, 2.0],
        equalities: CscMatrix::new(CscPattern::new(1, 2, &[0, 1, 1], &[0]), &[1.0]),
        inequalities: CscMatrix::new(CscPattern::new(1, 2, &[0, 0, 1], &[0]), &[-1.0]),
        equality_rhs: &[1.0],
        inequality_rhs: &[-2.0],
    };
    let pattern = CscPattern::new(4, 4, &[0, 1, 2, 4, 6], &[0, 1, 0, 2, 1, 3]);
    let mut parent = [0; 4];
    let mut offsets = [0; 5];
    let mut flags = [0; 4];
    analyze_upper(pattern, &mut parent, &mut offsets, &mut flags).unwrap();
    let plan = KktPlan {
        pattern,
        symbolic: LdlSymbolic::new(&parent, &offsets),
        p_to_kkt: &[0, 1],
        e_to_kkt: &[2],
        g_to_kkt: &[4],
        rho_to_kkt: &[3, 5],
    };
    let mut primal = [0.0; 2];
    let mut dual = [0.0; 2];
    let mut kkt_values = [0.0; 6];
    let mut rhs = [0.0; 4];
    let mut ldl_scratch = [0.0; 4];
    let mut ldl_row_indices = [0; 2];
    let mut ldl_values = [0.0; 2];
    let mut ldl_d = [0.0; 4];
    let mut ldl_work = [0.0; 4];
    let mut ldl_pattern = [0; 4];
    let mut ldl_flag = [0; 4];
    let mut ldl_column_counts = [0; 4];
    let mut x = [0.0; 2];
    let mut y = [0.0; 2];
    let mut z = [0.0; 1];
    let mut s = [0.0; 1];
    let mut dy = [0.0; 1];
    let mut dz = [0.0; 1];
    let mut ds = [0.0; 1];
    let mut predictor = [0.0; 4];
    let mut corrector = [0.0; 1];
    let mut primal_residual = [0.0; 2];
    let mut dual_residual = [0.0; 2];
    let mut equality_scratch = [0.0; 1];
    let mut inequality_scratch = [0.0; 1];
    let mut workspace = Workspace {
        primal: &mut primal,
        dual: &mut dual,
        kkt_values: &mut kkt_values,
        rhs: &mut rhs,
        ldl_scratch: &mut ldl_scratch,
        ldl_row_indices: &mut ldl_row_indices,
        ldl_values: &mut ldl_values,
        ldl_d: &mut ldl_d,
        ldl_work: &mut ldl_work,
        ldl_pattern: &mut ldl_pattern,
        ldl_flag: &mut ldl_flag,
        ldl_column_counts: &mut ldl_column_counts,
        x: &mut x,
        y: &mut y,
        z: &mut z,
        s: &mut s,
        dy: &mut dy,
        dz: &mut dz,
        ds: &mut ds,
        predictor: &mut predictor,
        corrector: &mut corrector,
        primal_residual: &mut primal_residual,
        dual_residual: &mut dual_residual,
        equality_scratch: &mut equality_scratch,
        inequality_scratch: &mut inequality_scratch,
    };
    let mut solver =
        Solver::setup_canonical(problem, plan, preconditioner, &mut workspace).unwrap();
    solver.set_parameters(1.0e-4, 100).unwrap();
    run(&mut solver, &mut workspace);
}

fn assert_cold_entry(x: &[f32], y: &[f32], z: &[f32], warm: bool) {
    assert!(!warm);
    assert_eq!(x, &[0.0, 0.0]);
    assert_eq!(y, &[0.0, 1.0]);
    assert_eq!(z, &[1.0]);
}

#[test]
fn repeat_consumes_nonzero_equality_and_inequality_duals_and_slacks() {
    for preconditioner in [
        None,
        Some(StaticPreconditioner::new(1.0, &[2.0, 3.0], &[1.0, 1.0])),
    ] {
        with_solver(preconditioner, |solver, workspace| {
            // First bind must not consume arbitrary preexisting arena contents.
            workspace.primal.fill(91.0);
            workspace.dual.fill(92.0);
            workspace.x.fill(93.0);
            workspace.y.fill(94.0);
            workspace.s.fill(-95.0);
            workspace.z.fill(-96.0);
            let first = solver.solve_with_entry_observer(workspace, assert_cold_entry);
            assert_eq!(first.status, QpSolveStatus::Solved, "{first:?}");
            assert!((workspace.primal[0] - 1.0).abs() < 1.0e-2);
            assert!((workspace.primal[1] - 2.0).abs() < 1.0e-2);
            let retained_x = [workspace.x[0], workspace.x[1]];
            let retained_y = [workspace.y[0], workspace.y[1]];
            let retained_s = workspace.s[0];
            let retained_z = workspace.z[0];
            assert!(retained_y[0] < -1.0);
            assert!(retained_y[1] > 1.0);
            assert!(retained_z > 1.0);
            assert!(retained_s > 0.0);
            // Full reuse consumes scaled x, not an unrelated unscaled output.
            workspace.primal.fill(f32::NAN);
            workspace.dual.fill(f32::NAN);
            solver.set_retained_warm_state(true);
            let mut observed = false;
            let second = solver.solve_with_entry_observer(workspace, |x, y, z, warm| {
                observed = true;
                assert!(warm);
                assert_eq!(x, &retained_x);
                assert_eq!(y, &retained_y);
                assert_eq!(z, &[retained_z]);
            });
            assert!(observed);
            assert_eq!(second.status, QpSolveStatus::Solved, "{second:?}");
            // At an already converged entry no iteration can obscure whether
            // the actual retained slack and inequality multiplier survived.
            assert_eq!(second.iterations, 0);
            assert_eq!(workspace.s[0], retained_s);
            assert_eq!(workspace.z[0], retained_z);
        });
    }
}

#[test]
fn disabling_warm_or_clearing_marker_reinitializes_all_state() {
    with_solver(None, |solver, workspace| {
        assert_eq!(solver.solve(workspace).status, QpSolveStatus::Solved);
        solver.set_retained_warm_state(true);
        solver.set_warm_start(false);
        let disabled = solver.solve_with_entry_observer(workspace, assert_cold_entry);
        assert_eq!(disabled.status, QpSolveStatus::Solved, "{disabled:?}");
        solver.set_warm_start(true);
        solver.set_retained_warm_state(false);
        workspace.primal.fill(f32::NAN);
        workspace.x.fill(f32::NAN);
        workspace.y.fill(f32::NAN);
        workspace.s.fill(f32::NAN);
        workspace.z.fill(f32::NAN);
        let reset = solver.solve_with_entry_observer(workspace, assert_cold_entry);
        assert_eq!(reset.status, QpSolveStatus::Solved, "{reset:?}");
    });
}

#[test]
fn explicit_primal_start_does_not_claim_initialized_dual_state() {
    with_solver(None, |solver, workspace| {
        workspace.y.fill(97.0);
        workspace.s.fill(-98.0);
        workspace.z.fill(-99.0);
        solver.warm_start(&[3.0, 4.0], workspace).unwrap();
        let mut observed = false;
        let report = solver.solve_with_entry_observer(workspace, |x, y, z, warm| {
            observed = true;
            assert!(!warm);
            assert_eq!(x, &[3.0, 4.0]);
            assert_eq!(y, &[0.0, 0.5]);
            assert_eq!(z, &[0.5]);
        });
        assert!(observed);
        assert_eq!(report.status, QpSolveStatus::Solved, "{report:?}");
    });
}

#[test]
fn reset_marker_also_discards_a_pending_explicit_primal_start() {
    with_solver(None, |solver, workspace| {
        solver.warm_start(&[3.0, 4.0], workspace).unwrap();
        solver.set_retained_warm_state(false);
        let report = solver.solve_with_entry_observer(workspace, assert_cold_entry);
        assert_eq!(report.status, QpSolveStatus::Solved, "{report:?}");
    });
}

#[test]
fn malformed_retained_state_fails_typed_without_observation_or_fallback() {
    for malformed in 0..8 {
        with_solver(None, |solver, workspace| {
            assert_eq!(solver.solve(workspace).status, QpSolveStatus::Solved);
            match malformed {
                0 => workspace.x[0] = f32::NAN,
                1 => workspace.y[0] = f32::INFINITY,
                2 => workspace.s[0] = f32::NAN,
                3 => workspace.s[0] = 0.0,
                4 => workspace.s[0] = -1.0,
                5 => workspace.z[0] = f32::INFINITY,
                6 => workspace.z[0] = 0.0,
                7 => workspace.z[0] = -1.0,
                _ => unreachable!(),
            }
            solver.set_retained_warm_state(true);
            let failed = solver.solve_with_entry_observer(workspace, |_, _, _, _| {
                panic!("invalid retained state must not enter iterations")
            });
            assert_eq!(failed.status, QpSolveStatus::NumericalFailure);
            assert_eq!(failed.iterations, 0);
            assert!(failed.primal_residual.is_finite());
            assert!(failed.dual_residual.is_finite());
            assert!(failed.duality_gap.is_finite());
            // Failure clears eligibility even while warm-start settings stay on.
            let recovered = solver.solve_with_entry_observer(workspace, assert_cold_entry);
            assert_eq!(recovered.status, QpSolveStatus::Solved, "{recovered:?}");
        });
    }
}

#[test]
fn iteration_limit_does_not_initialize_a_retained_warm_state() {
    with_solver(None, |solver, workspace| {
        solver.set_parameters(1.0e-4, 1).unwrap();
        assert_eq!(
            solver.solve(workspace).status,
            QpSolveStatus::IterationLimit
        );
        solver.set_parameters(1.0e-4, 100).unwrap();
        let report = solver.solve_with_entry_observer(workspace, assert_cold_entry);
        assert_eq!(report.status, QpSolveStatus::Solved, "{report:?}");
    });
}
