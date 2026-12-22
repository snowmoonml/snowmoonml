-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Describe each logical matrix as a dense row-major matrix or its transpose.
return function(rows, columns, row_stride, column_stride)
    if (columns == 1 or column_stride == 1) and (rows == 1 or row_stride >= columns) then
        return false, rows == 1 and columns or row_stride
    end
    if (rows == 1 or row_stride == 1) and (columns == 1 or column_stride >= rows) then
        return true, columns == 1 and rows or column_stride
    end
end
