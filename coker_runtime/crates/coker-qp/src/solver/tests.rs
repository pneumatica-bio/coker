use super::*;
use crate::{analyze_upper, CscPattern};
#[test]
fn canonical_coupled_upper_hessian_solves_in_original_coordinates() {
    for off_diagonal in [-2.6, 0.0, 2.6] {
        for preconditioner in [None, Some(StaticPreconditioner::new(0.5, &[2.0, 3.0], &[]))] {
            let diagonal = 4.6;
            let expected = [1.0, -2.0];
            let p_values = [diagonal, off_diagonal, diagonal];
            let linear = [
                -diagonal * expected[0] - off_diagonal * expected[1],
                -off_diagonal * expected[0] - diagonal * expected[1],
            ];
            let pattern = CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]);
            let empty = CscMatrix::new(CscPattern::new(0, 2, &[0, 0, 0], &[]), &[]);
            let problem = CanonicalQpProblem {
                hessian: CscMatrix::new(pattern, &p_values),
                linear: &linear,
                equalities: empty,
                inequalities: empty,
                equality_rhs: &[],
                inequality_rhs: &[],
            };
            let mut parent = [0; 2];
            let mut l_offsets = [0; 3];
            let mut flags = [0; 2];
            analyze_upper(pattern, &mut parent, &mut l_offsets, &mut flags).unwrap();
            let mut primal = [0.0; 2];
            let mut dual = [];
            let mut kkt_values = [0.0; 3];
            let mut rhs = [0.0; 2];
            let mut ldl_scratch = [0.0; 2];
            let mut ldl_row_indices = [0; 1];
            let mut ldl_values = [0.0; 1];
            let mut ldl_d = [0.0; 2];
            let mut ldl_work = [0.0; 2];
            let mut ldl_pattern = [0; 2];
            let mut ldl_flag = [0; 2];
            let mut ldl_column_counts = [0; 2];
            let mut x = [0.0; 2];
            let mut y = [];
            let mut z = [];
            let mut s = [];
            let mut dy = [];
            let mut dz = [];
            let mut ds = [];
            let mut predictor = [0.0; 2];
            let mut corrector = [];
            let mut primal_residual = [];
            let mut dual_residual = [0.0; 2];
            let mut equality_scratch = [];
            let mut inequality_scratch = [];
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
            let plan = KktPlan {
                pattern,
                symbolic: LdlSymbolic::new(&parent, &l_offsets),
                p_to_kkt: &[0, 1, 2],
                e_to_kkt: &[],
                g_to_kkt: &[],
                rho_to_kkt: &[],
            };
            let mut solver =
                Solver::setup_canonical(problem, plan, preconditioner, &mut workspace).unwrap();
            solver.set_parameters(1.0e-6, 100).unwrap();
            for _ in 0..3 {
                let report = solver.solve(&mut workspace);
                assert_eq!(report.status, QpSolveStatus::Solved, "{report:?}");
                for (index, &value) in workspace.primal.iter().enumerate() {
                    assert!(
                        (value - expected[index]).abs() <= 2.0e-3,
                        "off-diagonal {off_diagonal}, scaling {preconditioner:?}: actual {:?}, expected {expected:?}",
                        workspace.primal
                    );
                }
                let [a, b] = [workspace.primal[0], workspace.primal[1]];
                let stationarity = [
                    diagonal * a + off_diagonal * b + linear[0],
                    off_diagonal * a + diagonal * b + linear[1],
                ];
                assert!(max_abs(&stationarity) <= 2.0e-3, "{stationarity:?}");
                solver.set_retained_warm_state(true);
            }
        }
    }
}

#[test]
fn post_limit_status_requires_a_valid_primal_farkas_certificate() {
    let equalities = CscMatrix::new(CscPattern::new(0, 1, &[0, 0], &[]), &[]);
    let inequalities = CscMatrix::new(CscPattern::new(2, 1, &[0, 2], &[0, 1]), &[1.0, -1.0]);
    for (case, bounds, valid, expected) in [
        (
            "infeasible",
            [0.0, -1.0],
            true,
            QpSolveStatus::PrimalInfeasible,
        ),
        ("feasible", [1.0, 1.0], false, QpSolveStatus::IterationLimit),
    ] {
        let certificate = verify_primal_farkas_certificate(
            PrimalFarkasProblem {
                equalities,
                inequalities,
                equality_rhs: &[],
                inequality_rhs: &bounds,
            },
            &[],
            &[2.0, 2.0],
            None,
        )
        .unwrap();
        assert_eq!(certificate.valid, valid, "{case}: {certificate:?}");
        assert_eq!(
            status_after_iteration_limit(Some(certificate)),
            expected,
            "{case}"
        );
    }
    assert_eq!(
        status_after_iteration_limit(None),
        QpSolveStatus::IterationLimit
    );
}

#[test]
fn canonical_upper_inequality_solves_without_iteration_zero_failure() {
    let p_pattern = CscPattern::new(2, 2, &[0, 1, 2], &[0, 1]);
    let g_pattern = CscPattern::new(1, 2, &[0, 1, 1], &[0]);
    let kkt_pattern = CscPattern::new(3, 3, &[0, 1, 2, 4], &[0, 1, 0, 2]);
    let p_values = [2.0, 2.0];
    let g_values = [-1.0];
    let q = [-6.0, 2.0];
    let h = [-1.5];
    let problem = CanonicalQpProblem {
        hessian: CscMatrix::new(p_pattern, &p_values),
        linear: &q,
        equalities: CscMatrix::new(CscPattern::new(0, 2, &[0, 0, 0], &[]), &[]),
        inequalities: CscMatrix::new(g_pattern, &g_values),
        equality_rhs: &[],
        inequality_rhs: &h,
    };
    let mut parent = [0_u32; 3];
    let mut l_offsets = [0_u32; 4];
    let mut flags = [0_u32; 3];
    analyze_upper(kkt_pattern, &mut parent, &mut l_offsets, &mut flags).unwrap();
    let symbolic = LdlSymbolic::new(&parent, &l_offsets);
    let mut primal = [0.0; 2];
    let mut dual = [0.0; 1];
    let mut ldl_row_indices = [0_u32; 1];
    let mut ldl_values = [0.0; 1];
    let mut kkt_values = [0.0; 4];
    let mut rhs = [0.0; 3];
    let mut ldl_scratch = [0.0; 3];
    let mut ldl_d = [0.0; 3];
    let mut ldl_work = [0.0; 3];
    let mut ldl_pattern = [0_u32; 3];
    let mut ldl_flag = [0_u32; 3];
    let mut ldl_counts = [0_u32; 3];
    let mut x = [0.0; 2];
    let mut y = [0.0; 1];
    let mut z = [0.0; 1];
    let mut s = [0.0; 1];
    let mut dy = [0.0; 1];
    let mut dz = [0.0; 1];
    let mut ds = [0.0; 1];
    let mut predictor = [0.0; 3];
    let mut corrector = [0.0; 1];
    let mut primal_residual = [0.0; 1];
    let mut dual_residual = [0.0; 2];
    let mut equality_scratch = [];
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
        ldl_column_counts: &mut ldl_counts,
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
    let mut solver = Solver::setup_canonical(
        problem,
        KktPlan {
            pattern: kkt_pattern,
            symbolic,
            p_to_kkt: &[0, 1],
            e_to_kkt: &[],
            g_to_kkt: &[2],
            rho_to_kkt: &[3],
        },
        None,
        &mut workspace,
    )
    .unwrap();
    solver.set_parameters(1.0e-4, 50).unwrap();
    let report = solver.solve(&mut workspace);
    assert_eq!(report.status, QpSolveStatus::Solved, "{report:?}");
    assert!(report.iterations > 0);
    assert!((workspace.primal[0] - 3.0).abs() < 1.0e-2);
    assert!((workspace.primal[1] + 1.0).abs() < 1.0e-2);
    let objective = workspace.primal[0].powi(2) - 6.0 * workspace.primal[0]
        + workspace.primal[1].powi(2)
        + 2.0 * workspace.primal[1]
        + 10.0;
    assert!(objective.abs() < 1.0e-2);
}
