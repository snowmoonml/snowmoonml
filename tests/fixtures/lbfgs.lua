-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0
-- Generated from PyTorch 2.16 LBFGS reference updates (float64).
return {
    quadratic_no_ls = {
        initial = { 2.0, -3.0 },
        target = { 1.0, 1.0 },
        settings = { lr = 0.2, max_iter = 3, history_size = 3 },
        maximize = false,
        steps = {
            { parameter = { 1.768, -2.0720000000000005 }, returned = 17.0, func_evals = 3, n_iter = 2, t = 0.2, H_diag = 0.4999999999999996, ro = { 18.38235294117645 } },
            { parameter = { 1.49152, -0.9660800000000005 }, returned = 10.027008000000004, func_evals = 6, n_iter = 4, t = 0.2, H_diag = 0.49999999999999994, ro = { 18.38235294117645, 0.7978451797385633, 1.2466330933415024 } },
        },
    },
    quadratic_wolfe = {
        initial = { 2.0, -3.0 },
        target = { 1.0, 1.0 },
        settings = { lr = 1.0, max_iter = 5, line_search_fn = 'strong_wolfe', history_size = 2 },
        maximize = false,
        steps = {
            { parameter = { 0.9999999999999998, 1.0000000000000009 }, returned = 17.0, func_evals = 3, n_iter = 2, t = 1.0, H_diag = 0.5000000000000001, ro = { 0.7352941176470589 } },
            { parameter = { 0.9999999999999998, 1.0000000000000009 }, returned = 8.38164711797325e-31, func_evals = 4, n_iter = 2, t = 1.0, H_diag = 0.5000000000000001, ro = { 0.7352941176470589 } },
        },
    },
    quadratic_maximize = {
        initial = { 2.0, -3.0 },
        target = { 1.0, 1.0 },
        settings = { lr = 1.0, max_iter = 4, line_search_fn = 'strong_wolfe', maximize = true },
        maximize = true,
        steps = {
            { parameter = { 0.9999999999999998, 1.0000000000000009 }, returned = -17.0, func_evals = 3, n_iter = 2, t = 1.0, H_diag = 0.5000000000000001, ro = { 0.7352941176470589 } },
            { parameter = { 0.9999999999999998, 1.0000000000000009 }, returned = -8.38164711797325e-31, func_evals = 4, n_iter = 2, t = 1.0, H_diag = 0.5000000000000001, ro = { 0.7352941176470589 } },
        },
    },
    quadratic_history = {
        initial = { 2.0, -3.0, 1.0 },
        target = { 0.0, 0.0, 0.0 },
        settings = { lr = 0.1, max_iter = 5, history_size = 2 },
        maximize = false,
        steps = {
            { parameter = { 1.2903300000000004, -1.9354949999999993, 0.6451650000000002 }, returned = 14.0, func_evals = 5, n_iter = 5, t = 0.1, H_diag = 0.49999999999999994, ro = { 4.559901141343259, 5.629507581905255 } },
            { parameter = { 0.7619269617000002, -1.1428904425499995, 0.3809634808500001 }, returned = 5.827330281149998, func_evals = 10, n_iter = 10, t = 0.1, H_diag = 0.4999999999999997, ro = { 13.077668754154956, 16.145270066857936 } },
            { parameter = { 0.4499102516142331, -0.6748653774213492, 0.22495512580711655 }, returned = 2.0318644323788755, func_evals = 15, n_iter = 15, t = 0.1, H_diag = 0.5, ro = { 37.50638769177786, 46.30418233552825 } },
        },
    },
    rosenbrock_wolfe = {
        initial = { -1.2, 1.0, 0.5 },
        objective = 'rosenbrock',
        settings = { lr = 1.0, max_iter = 10, line_search_fn = 'strong_wolfe', history_size = 3, tolerance_grad = 1e-09, tolerance_change = 1e-12 },
        maximize = false,
        steps = {
            { parameter = { -0.78889504061653, 0.6025635416983801, 0.3607471832929766 }, returned = 49.224999999999994, func_evals = 12, n_iter = 9, t = 1.0, H_diag = 0.004357109516729879, ro = { 116.39315944025358, 70.7737741834616, 3.9243995265430427 } },
            { parameter = { -0.1309289406933536, 0.02086998339065117, -0.00938748830500725 }, returned = 3.4108322850317148, func_evals = 25, n_iter = 19, t = 0.0, H_diag = 0.007851457281599217, ro = { 15.448355195154274, 17.439505333771265, 6.517032368594757 } },
            { parameter = { 0.6021973312272219, 0.34588181500606224, 0.11211556576603059 }, returned = 2.2487433882689687, func_evals = 37, n_iter = 27, t = 1.0, H_diag = 0.004868978138209649, ro = { 1.4290885567884348, 2.2341500500824454, 0.7005953381284865 } },
        },
    },
}
