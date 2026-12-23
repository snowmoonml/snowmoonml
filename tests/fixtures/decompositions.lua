-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0
-- Generated decomposition inputs and reference singular/eigen values from PyTorch.
return {
    eigh2 = { shape = { 2, 2 }, values = { 2.0, 0.5, 0.5, 1.0 } },
    eigh2_values = { shape = { 2 }, values = { 0.7928932188134525, 2.2071067811865475 } },
    eigh3 = { shape = { 3, 3 }, values = { 4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0 } },
    eigh3_values = { shape = { 3 }, values = { 1.8816802101698977, 2.3867603743778885, 4.731559415452213 } },
    eigh_batch = { shape = { 2, 2, 2 }, values = { 2.0, 0.5, 0.5, 1.0, 5.0, 1.0, 1.0, 2.0 } },
    eigh_batch_values = { shape = { 2, 2 }, values = { 0.7928932188134525, 2.2071067811865475, 1.6972243622680054, 5.302775637731995 } },
    eigh_diag = { shape = { 3, 3 }, values = { 3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0 } },
    eigh_diag_values = { shape = { 3 }, values = { 1.0, 2.0, 3.0 } },
    svd32 = { shape = { 3, 2 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 } },
    svd32_values = { shape = { 2 }, values = { 9.52551809156511, 0.5143005806586446 } },
    svd23 = { shape = { 2, 3 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 } },
    svd23_values = { shape = { 2 }, values = { 9.508032000695724, 0.7728696356734847 } },
    svd2x2 = { shape = { 2, 2 }, values = { 1.0, 0.2, 0.4, 2.0 } },
    svd33 = { shape = { 3, 3 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0 } },
    svd33_values = { shape = { 3 }, values = { 17.412505166808597, 0.8751613501104366, 0.19686652111743008 } },
    svd_batch = { shape = { 2, 3, 2 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 0.0, 1.0, 0.0, 3.0, 1.0 } },
    svd_batch_values = { shape = { 2, 2 }, values = { 9.52551809156511, 0.5143005806586446, 3.8286956697598957, 0.584028653716428 } },
    qr32 = { shape = { 3, 2 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 } },
    qr23 = { shape = { 2, 3 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 } },
    qr_batch = { shape = { 2, 3, 2 }, values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0 } },
}
