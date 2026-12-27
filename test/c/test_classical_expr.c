// This code is part of Qiskit.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

#include "bigint.h"
#include "common.h"
#include <complex.h>
#include <inttypes.h>
#include <qiskit.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// TODO: remove these forward declarations
// These are used for generating classical expressions for testing. They are non-public C API
// functions which should be removed once we have C API for generating classical expressions.
QkExprNode *inner_test_expression_structs();
QkExprNode *inner_test_unary_expr_ops(QkUnaryOpType);
QkExprNode *inner_test_binary_expr_ops(QkBinaryOpType);
QkExprNode *inner_test_expr_kinds_and_types(QkExprNodeKind, QkExprTypeInfo);
QkExprNode *inner_test_value(QkExprType, bool, QkDurationInfo, double, uint64_t);
QkValue *inner_test_value_biguint(const uint8_t *, size_t, bool, uint32_t);
void inner_test_old_style_vars(const QkCircuit *, uint32_t, QkExprNode **);
void *inner_expr_free(QkExprNode *);
void *inner_value_free(QkValue *);

/*
 * Test that expression tree structure is captured correctly via the information structs
 */
static int test_expr_info_structs(void) {
    // Build an expression with the following structure:
    // Index(
    //     'v1',
    //     Cast(
    //         Unary(LOGIC_NOT,
    //             Binary(GREATER,
    //                 'v1',
    //                 Value(5)
    //             )
    //         )
    //         Uint(1)
    //     )
    // )
    QkExprNode *expr = inner_test_expression_structs();

    int result = Ok;

    QkExprNodeKind kind = qk_expr_kind(expr);
    if (kind != QkExprNodeKind_Index) {
        fprintf(stderr, "Expected Index node, got %d\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkIndexExprInfo index_info = qk_expr_index_info(expr);
    QkExprNodeKind target_kind = qk_expr_kind(index_info.target);
    if (target_kind != QkExprNodeKind_Var) {
        fprintf(stderr, "Expected Var node for target, got %d\n", target_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkExprNodeKind index_kind = qk_expr_kind(index_info.index);
    if (index_kind != QkExprNodeKind_Cast) {
        fprintf(stderr, "Expected Cast node for index, got %d\n", index_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkCastExprInfo cast_info = qk_expr_cast_info(index_info.index);
    if (cast_info.ty.ty != QkExprType_Uint || cast_info.ty.width != 1) {
        fprintf(stderr, "Expected Cast to Uint(1), got type %d width %d\n", cast_info.ty.ty,
                cast_info.ty.width);
        result = EqualityError;
        goto cleanup;
    }

    QkExprNodeKind cast_operand_kind = qk_expr_kind(cast_info.operand);
    if (cast_operand_kind != QkExprNodeKind_Unary) {
        fprintf(stderr, "Expected Unary node for cast operand, got %d\n", cast_operand_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkUnaryExprInfo unary_info = qk_expr_unary_info(cast_info.operand);
    if (unary_info.op != QkUnaryOpType_LogicNot) {
        fprintf(stderr, "Expected LogicNot operation, got %d\n", unary_info.op);
        result = EqualityError;
        goto cleanup;
    }

    QkExprNodeKind unary_operand_kind = qk_expr_kind(unary_info.operand);
    if (unary_operand_kind != QkExprNodeKind_Binary) {
        fprintf(stderr, "Expected Binary node for unary operand, got %d\n", unary_operand_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkBinaryExprInfo binary_info = qk_expr_binary_info(unary_info.operand);
    if (binary_info.op != QkBinaryOpType_Greater) {
        fprintf(stderr, "Expected Greater operation, got %d\n", binary_info.op);
        result = EqualityError;
        goto cleanup;
    }

    QkExprNodeKind left_kind = qk_expr_kind(binary_info.left);
    if (left_kind != QkExprNodeKind_Var) {
        fprintf(stderr, "Expected Var node for left operand, got %d\n", left_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkExprNodeKind right_kind = qk_expr_kind(binary_info.right);
    if (right_kind != QkExprNodeKind_Value) {
        fprintf(stderr, "Expected Value node for right operand, got %d\n", right_kind);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    inner_expr_free(expr);

    return result;
}

/*
 * Test that unary and binary op types are assigned and retrieved correctly
 */
static int test_op_types_roundtrip(void) {
    int result = Ok;
    QkExprNode *expr = NULL;

    for (int op = QkUnaryOpType_BitNot; op <= QkUnaryOpType_Negate; op++) {
        QkUnaryOpType expected_op = (QkUnaryOpType)op;

        expr = inner_test_unary_expr_ops(expected_op);

        QkExprNodeKind kind = qk_expr_kind(expr);
        if (kind != QkExprNodeKind_Unary) {
            fprintf(stderr, "Expected Unary expression node, got %d\n", kind);
            result = EqualityError;
            goto cleanup;
        }

        QkUnaryExprInfo unary_info = qk_expr_unary_info(expr);
        if (unary_info.op != expected_op) {
            fprintf(stderr, "Unary op type mismatch: expected %d, got %d\n", expected_op,
                    unary_info.op);
            result = EqualityError;
            goto cleanup;
        }

        inner_expr_free(expr);
    }

    for (size_t op = QkBinaryOpType_BitAnd; op <= QkBinaryOpType_Div; op++) {
        QkBinaryOpType expected_op = (QkBinaryOpType)op;

        expr = inner_test_binary_expr_ops(expected_op);

        QkExprNodeKind kind = qk_expr_kind(expr);
        if (kind != QkExprNodeKind_Binary) {
            fprintf(stderr, "Expected Binary expression node, got %d\n", kind);
            result = EqualityError;
            goto cleanup;
        }

        QkBinaryExprInfo binary_info = qk_expr_binary_info(expr);
        if (binary_info.op != expected_op) {
            fprintf(stderr, "Op type mismatch: expected %d, got %d\n", expected_op, binary_info.op);
            result = EqualityError;
            goto cleanup;
        }

        inner_expr_free(expr);
    }

    expr = NULL;

cleanup:
    if (expr)
        inner_expr_free(expr);

    return result;
}

/*
 * Test that kind and expr types round trip
 */
static int test_expr_kind_and_type(void) {
    int result = Ok;
    QkExprNodeKind kinds_to_check[] = {QkExprNodeKind_Unary, QkExprNodeKind_Binary,
                                       QkExprNodeKind_Cast, QkExprNodeKind_Index};
    QkExprNode *expr = NULL;

    for (size_t kind_idx = 0; kind_idx < 4; kind_idx++) {
        QkExprNodeKind kind = kinds_to_check[kind_idx];

        for (size_t ty = QkExprType_Bool; ty <= QkExprType_Uint; ty++) {
            QkExprTypeInfo type_info = {(QkExprType)ty, ty == QkExprType_Uint ? 8 : 0};

            expr = inner_test_expr_kinds_and_types(kind, type_info);

            QkExprNodeKind result_kind = qk_expr_kind(expr);
            if (result_kind != kind) {
                fprintf(stderr, "Kind mismatch: expected %d, got %d\n", kind, result_kind);
                result = EqualityError;
                goto cleanup;
            }

            QkExprTypeInfo result_type;
            switch (result_kind) {
            case QkExprNodeKind_Unary: {
                QkUnaryExprInfo info = qk_expr_unary_info(expr);
                result_type = info.ty;
                break;
            }
            case QkExprNodeKind_Binary: {
                QkBinaryExprInfo info = qk_expr_binary_info(expr);
                result_type = info.ty;
                break;
            }
            case QkExprNodeKind_Cast: {
                QkCastExprInfo info = qk_expr_cast_info(expr);
                result_type = info.ty;
                break;
            }
            case QkExprNodeKind_Index: {
                QkIndexExprInfo info = qk_expr_index_info(expr);
                result_type = info.ty;
                break;
            }
            default:
                fprintf(stderr, "Unexpected kind for type checking: %d\n", result_kind);
                result = EqualityError;
                goto cleanup;
            }

            if (result_type.ty != type_info.ty) {
                fprintf(stderr, "Type mismatch: expected %d, got %d\n", type_info.ty,
                        result_type.ty);
                result = EqualityError;
                goto cleanup;
            }

            if (type_info.ty == QkExprType_Uint && result_type.width != type_info.width) {
                fprintf(stderr, "Width mismatch for Uint: expected %d, got %d\n", type_info.width,
                        result_type.width);
                result = EqualityError;
                goto cleanup;
            }

            inner_expr_free(expr);
        }
    }

    expr = NULL;

cleanup:
    if (expr)
        inner_expr_free(expr);

    return result;
}

/*
 * Test variable queries and property handling
 */
static int test_expr_var(void) {
    int result = Ok;
    QkExprNode *expr = NULL;

    for (uint8_t ty = QkExprType_Bool; ty <= QkExprType_Uint; ty++) {
        QkExprTypeInfo type_info = {ty, ty == QkExprType_Uint ? 8 : 0};

        expr = inner_test_expr_kinds_and_types(QkExprNodeKind_Var, type_info);
        QkExprNodeKind kind = qk_expr_kind(expr);
        if (kind != QkExprNodeKind_Var) {
            fprintf(stderr, "Expected Var node, got %d\n", kind);
            result = EqualityError;
            goto cleanup;
        }

        const QkVar *var = qk_expr_as_var(expr);
        if (var == NULL) {
            fprintf(stderr, "qk_expr_as_var returned NULL for Var expression\n");
            result = EqualityError;
            goto cleanup;
        }

        char *name = qk_var_name(var);
        if (name == NULL) {
            fprintf(stderr, "qk_var_name returned NULL\n");
            result = EqualityError;
            goto cleanup;
        }

        if (strcmp(name, "test_var") != 0) {
            fprintf(stderr, "Expected var name 'test_var', got '%s'\n", name);
            qk_str_free(name);
            result = EqualityError;
            goto cleanup;
        }
        qk_str_free(name);

        QkExprTypeInfo var_type = qk_var_type_info(var);
        if (var_type.ty != type_info.ty) {
            fprintf(stderr, "Var type mismatch: expected %d, got %d\n", type_info.ty, var_type.ty);
            result = EqualityError;
            goto cleanup;
        }

        if (type_info.ty == QkExprType_Uint && var_type.width != type_info.width) {
            fprintf(stderr, "Var width mismatch: expected %d, got %d\n", type_info.width,
                    var_type.width);
            result = EqualityError;
            goto cleanup;
        }

        inner_expr_free(expr);
    }

    expr = NULL;

    // A standalone var reports its kind as such.
    expr =
        inner_test_expr_kinds_and_types(QkExprNodeKind_Var, (QkExprTypeInfo){QkExprType_Uint, 8});
    QkVarKind kind = qk_var_kind(qk_expr_as_var(expr));
    if (kind != QkVarKind_Standalone) {
        fprintf(stderr, "Expected QkVarKind_Standalone, got %d\n", kind);
        result = EqualityError;
        goto cleanup;
    }
    inner_expr_free(expr);
    expr = NULL;

    // Build a circuit with two loose clbits followed by a 2-bit register "c1", so the old-style
    // vars below resolve against it: the register maps onto circuit clbits [2, 3].
    QkCircuit *circuit = qk_circuit_new(1, 2);
    QkClassicalRegister *creg = qk_classical_register_new(2, "c1");
    qk_circuit_add_classical_register(circuit, creg);
    qk_classical_register_free(creg);

    // An unrelated circuit, to check the "bit is not in this circuit" path.
    QkCircuit *other_circuit = qk_circuit_new(1, 2);

    QkExprNode *var_nodes[2];
    inner_test_old_style_vars(circuit, 1, var_nodes);

    // The first var is a Bit variable
    const QkVar *var = qk_expr_as_var(var_nodes[0]);
    QkExprTypeInfo var_type_info = qk_var_type_info(var);

    if (var_type_info.ty != QkExprType_Bool) {
        fprintf(stderr, "Expected var type to be QkExprType_Bool, got %d\n", var_type_info.ty);
        result = EqualityError;
        goto cleanup_vars;
    }

    char *name = qk_var_name(var);
    if (name != NULL) {
        fprintf(stderr, "Expected var name to be NULL, got %s\n", name);
        qk_str_free(name);
        result = EqualityError;
        goto cleanup_vars;
    }

    kind = qk_var_kind(var);
    if (kind != QkVarKind_Bit) {
        fprintf(stderr, "Expected QkVarKind_Bit, got %d\n", kind);
        result = EqualityError;
        goto cleanup_vars;
    }

    uint32_t clbit = qk_var_clbit(var, circuit);
    if (clbit != 1) {
        fprintf(stderr, "Expected bit var to wrap clbit 1, got %u\n", clbit);
        result = EqualityError;
        goto cleanup_vars;
    }

    // The same bit is not part of an unrelated circuit.
    clbit = qk_var_clbit(var, other_circuit);
    if (clbit != UINT32_MAX) {
        fprintf(stderr, "Expected UINT32_MAX for a foreign circuit, got %u\n", clbit);
        result = EqualityError;
        goto cleanup_vars;
    }

    // The second var is a Register variable.
    var = qk_expr_as_var(var_nodes[1]);
    var_type_info = qk_var_type_info(var);

    if (var_type_info.ty != QkExprType_Uint) {
        fprintf(stderr, "Expected var type to be QkExprType_Uint, got %d\n", var_type_info.ty);
        result = EqualityError;
        goto cleanup_vars;
    }

    name = qk_var_name(var);
    if (name != NULL) {
        fprintf(stderr, "Expected var name to be NULL, got %s\n", name);
        qk_str_free(name);
        result = EqualityError;
        goto cleanup_vars;
    }

    kind = qk_var_kind(var);
    if (kind != QkVarKind_Register) {
        fprintf(stderr, "Expected QkVarKind_Register, got %d\n", kind);
        result = EqualityError;
        goto cleanup_vars;
    }

    // The register view is borrowed from the expression, so it must not be freed.
    const QkClassicalRegister *var_reg = qk_var_register(var);
    if (var_reg == NULL) {
        fprintf(stderr, "qk_var_register returned NULL for a register var\n");
        result = NullptrError;
        goto cleanup_vars;
    }

    char *reg_name = qk_classical_register_name(var_reg);
    if (strcmp(reg_name, "c1") != 0) {
        fprintf(stderr, "Expected register name 'c1', got '%s'\n", reg_name);
        qk_str_free(reg_name);
        result = EqualityError;
        goto cleanup_vars;
    }
    qk_str_free(reg_name);

    // Querying a variable of the wrong kind yields a sentinel rather than aborting. `var` is the
    // register variable, so it has no classical bit to report.
    if (qk_var_clbit(var, circuit) != UINT32_MAX) {
        fprintf(stderr, "Expected UINT32_MAX from qk_var_clbit on a register var\n");
        result = EqualityError;
        goto cleanup_vars;
    }

cleanup_vars:
    inner_expr_free(var_nodes[0]);
    inner_expr_free(var_nodes[1]);
    qk_circuit_free(circuit);
    qk_circuit_free(other_circuit);

cleanup:
    if (expr)
        inner_expr_free(expr);

    return result;
}

/*
 * Test stretch queries and property handling
 */
static int test_expr_stretch(void) {
    int result = Ok;
    QkExprNode *expr = NULL;

    for (uint8_t ty = QkExprType_Bool; ty <= QkExprType_Uint; ty++) {
        QkExprTypeInfo type_info = {ty, ty == QkExprType_Uint ? 8 : 0};

        expr = inner_test_expr_kinds_and_types(QkExprNodeKind_Stretch, type_info);

        QkExprNodeKind kind = qk_expr_kind(expr);
        if (kind != QkExprNodeKind_Stretch) {
            fprintf(stderr, "Expected Stretch node, got %d\n", kind);
            result = EqualityError;
            goto cleanup;
        }

        const QkStretch *stretch = qk_expr_as_stretch(expr);
        if (stretch == NULL) {
            fprintf(stderr, "qk_expr_as_stretch returned NULL for Stretch expression\n");
            result = EqualityError;
            goto cleanup;
        }

        char *name = qk_stretch_name(stretch);
        if (name == NULL) {
            fprintf(stderr, "qk_stretch_name returned NULL\n");
            result = EqualityError;
            goto cleanup;
        }

        if (strcmp(name, "test_stretch") != 0) {
            fprintf(stderr, "Expected stretch name 'test_stretch', got '%s'\n", name);
            qk_str_free(name);
            result = EqualityError;
            goto cleanup;
        }
        qk_str_free(name);

        inner_expr_free(expr);
    }

    expr = NULL;

cleanup:
    if (expr)
        inner_expr_free(expr);

    return result;
}

/*
 * Test operations with values
 */
static int test_expr_value(void) {
    int result = Ok;
    QkDurationInfo duration_info = {QkDurationType_Dt, {.dt = 12345}};
    QkExprNode *expr = NULL;
    QkBigUint biguint_val = {0};

    for (uint8_t ty = QkExprType_Bool; ty <= QkExprType_Uint; ty++) {
        expr = inner_test_value((QkExprType)ty, true, duration_info, 3.14, 12345);

        QkExprNodeKind kind = qk_expr_kind(expr);
        if (kind != QkExprNodeKind_Value) {
            fprintf(stderr, "Expected Value node for Bool, got %d\n", kind);
            result = EqualityError;
            goto cleanup;
        }

        const QkValue *value = qk_expr_as_value(expr);
        if (value == NULL) {
            fprintf(stderr, "qk_expr_as_value returned NULL for Bool value\n");
            result = EqualityError;
            goto cleanup;
        }

        QkExprTypeInfo value_type_info = qk_value_type_info(value);
        switch (ty) {
        case QkExprType_Bool:
            if (value_type_info.ty != QkExprType_Bool) {
                fprintf(stderr, "Expected Bool type, got %d\n", value_type_info.ty);
                result = EqualityError;
                goto cleanup;
            }

            bool bool_val = qk_value_bool(value);
            if (bool_val != true) {
                fprintf(stderr, "Expected true, got %d\n", bool_val);
                result = EqualityError;
                goto cleanup;
            }
            break;
        case QkExprType_Duration:
            if (value_type_info.ty != QkExprType_Duration) {
                fprintf(stderr, "Expected Duration type, got %d\n", value_type_info.ty);
                result = EqualityError;
                goto cleanup;
            }

            QkDurationInfo result_duration = qk_value_duration_info(value);
            if (result_duration.ty != QkDurationType_Dt) {
                fprintf(stderr, "Expected Dt duration type, got %d\n", result_duration.ty);
                result = EqualityError;
                goto cleanup;
            }

            if (result_duration.value.dt != 12345) {
                fprintf(stderr, "Expected dt value 12345, got %" PRId64 "\n",
                        result_duration.value.dt);
                result = EqualityError;
                goto cleanup;
            }
            break;
        case QkExprType_Float:
            if (value_type_info.ty != QkExprType_Float) {
                fprintf(stderr, "Expected Float type, got %d\n", value_type_info.ty);
                result = EqualityError;
                goto cleanup;
            }

            double float_val = qk_value_float(value);
            if (float_val != 3.14) {
                fprintf(stderr, "Expected float value 3.14159, got %f\n", float_val);
                result = EqualityError;
                goto cleanup;
            }
            break;
        case QkExprType_Uint:
            if (value_type_info.ty != QkExprType_Uint) {
                fprintf(stderr, "Expected Uint type, got %d\n", value_type_info.ty);
                result = EqualityError;
                goto cleanup;
            }

            if (value_type_info.width != 4) {
                fprintf(stderr, "Expected Uint width to be 4, got %" PRIu32 "\n",
                        value_type_info.width);
                result = EqualityError;
                goto cleanup;
            }

            uint64_t uint_val = qk_value_uint(value);

            if (uint_val != 12345) {
                fprintf(stderr, "Expected uint value 12345, got %" PRIu64 "\n", uint_val);
                result = EqualityError;
                goto cleanup;
            }

            biguint_val = qk_value_biguint(value);

            if (biguint_val.num_limbs != 1) {
                fprintf(stderr, "Expected biguint value length 1 (one limb), got %zu\n",
                        biguint_val.num_limbs);
                result = EqualityError;
                goto cleanup;
            }
            if (biguint_val.limbs[0] != 12345) {
                fprintf(stderr, "Expected biguint value 12345, got %" PRIu64 "\n",
                        biguint_val.limbs[0]);
                result = EqualityError;
                goto cleanup;
            }
        }

        inner_expr_free(expr);
    }

    expr = NULL;

cleanup:
    if (expr)
        inner_expr_free(expr);

    if (biguint_val.limbs)
        qk_biguint_clear(&biguint_val);

    return result;
}

typedef struct {
    const char *label;

    const uint8_t *bytes;
    size_t bytes_len;
    bool bit_width_auto;
    uint32_t bit_width;

    QkBigUint expected;
} BigUint_TestCase;

static enum TestResult check_biguint_value(const BigUint_TestCase *tc) {
    enum TestResult result = Ok;

    QkValue *value =
        inner_test_value_biguint(tc->bytes, tc->bytes_len, tc->bit_width_auto, tc->bit_width);

    // Extract QkBigUint from QkValue (copy):
    QkBigUint actual = qk_value_biguint(value);

    if (!biguint_eq(actual, tc->expected)) {
        fprintf(stderr, "Unexpected QkBigUint value for '%s'\n", tc->label);
        biguint_debug_print(&tc->expected, "expected");
        biguint_debug_print(&actual, "actual");
        result = EqualityError;
    }

    qk_biguint_clear(&actual);
    if (!(actual.num_limbs == 0 && actual.limbs == NULL)) {
        fprintf(stderr, "Expected zeroed memory after calling 'qk_biguint_clear'\n");
        result = RuntimeError;
    }

    inner_value_free(value);

    return result;
}

/*
 * Test construction of `QkBigUint` from `QkValue`.
 */
static int test_expr_value_biguint(void) {
    enum TestResult result = Ok;

    // Data for constructing a testing QkValue.
    const uint8_t testdata[] = {
        /*  0.. 8 */ 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        /*  8..16 */ 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        /* 16..24 */ 0xEE, 0xDD, 0xCC, 0xBB, 0xAA, 0x99, 0x88, 0x77,
    };
    // Expected output data. Type is `uint64_t[]` so that comparison is endian-independent.
    const uint64_t expected_limbs[] = {
        0x0807060504030201,
        0xFFFFFFFFFFFFFFFF,
        0x778899AABBCCDDEE,
    };

    const BigUint_TestCase zero = {
        .label = "zero",
        .bytes = NULL,
        .bytes_len = 0,
        .bit_width_auto = true,
        .bit_width = 0,
        .expected = {.limbs = NULL, .num_limbs = 0},
    };
    result = check_biguint_value(&zero);
    if (result != Ok)
        return result;

    const BigUint_TestCase one_limb = {
        .label = "one_limb",
        .bytes = testdata,
        .bytes_len = 1 * sizeof(uint64_t),
        .bit_width_auto = true,
        .bit_width = 0,
        .expected = {.limbs = (uint64_t *)expected_limbs, .num_limbs = 1},
    };
    result = check_biguint_value(&one_limb);
    if (result != Ok)
        return result;

    const BigUint_TestCase two_limbs = {
        .label = "two_limbs",
        .bytes = testdata,
        .bytes_len = 2 * sizeof(uint64_t),
        .bit_width_auto = true,
        .bit_width = 0,
        .expected = {.limbs = (uint64_t *)expected_limbs, .num_limbs = 2},
    };
    result = check_biguint_value(&two_limbs);
    if (result != Ok)
        return result;

    const BigUint_TestCase three_limbs = {
        .label = "three_limbs",
        .bytes = testdata,
        .bytes_len = 3 * sizeof(uint64_t),
        .bit_width_auto = true,
        .bit_width = 0,
        .expected = {.limbs = (uint64_t *)expected_limbs, .num_limbs = 3},
    };
    result = check_biguint_value(&three_limbs);
    if (result != Ok)
        return result;

    // `bit_width` should be ignored.
    {
        const BigUint_TestCase zero_bitwidth = {
            .label = "zero_bitwidth",
            .bytes = testdata + (2 * sizeof(uint64_t)),
            .bytes_len = 1 * sizeof(uint64_t),
            .bit_width_auto = false, // <- notice: `bit_width` not auto-calculated.
            .bit_width = 0,
            .expected = {.limbs = (uint64_t *)&expected_limbs[2], .num_limbs = 1},
        };
        result = check_biguint_value(&zero_bitwidth);
        if (result != Ok)
            return result;

        BigUint_TestCase big_bitwidth = zero_bitwidth;
        big_bitwidth.label = "big_bitwidth";
        big_bitwidth.bit_width = 1000;
        result = check_biguint_value(&big_bitwidth);
        if (result != Ok)
            return result;
    }

    // Bigger BigUint
    {
        enum { BIG_LIMB_LEN = 2000 };
        static uint8_t big_bytes[BIG_LIMB_LEN * sizeof(uint64_t)];
        for (size_t i = 0; i < sizeof(big_bytes); i++)
            big_bytes[i] = (uint8_t)i;

        static uint64_t big_expected[BIG_LIMB_LEN];
        for (size_t limb_idx = 0; limb_idx < BIG_LIMB_LEN; limb_idx++) {
            for (size_t i = 0; i < sizeof(uint64_t); i++) {
                big_expected[limb_idx] |= (uint64_t)big_bytes[limb_idx * sizeof(uint64_t) + i]
                                          << (8 * i);
            }
        }

        const BigUint_TestCase big = {
            .label = "big",
            .bytes = big_bytes,
            .bytes_len = BIG_LIMB_LEN * sizeof(uint64_t),
            .bit_width_auto = true,
            .bit_width = 0,
            .expected = {.limbs = big_expected, .num_limbs = BIG_LIMB_LEN},
        };
        result = check_biguint_value(&big);
        if (result != Ok)
            return result;
    }

    return Ok;
}

/*
 * Test constructing standalone variables.
 */
static int test_var_new(void) {
    enum TestResult result = Ok;
    char *name = NULL;

    QkExprTypeInfo uint_ty = {QkExprType_Uint, 8};
    QkVar *var = qk_var_new("a", uint_ty);
    if (var == NULL) {
        fprintf(stderr, "Expected a var from qk_var_new, got NULL\n");
        result = NullptrError;
        goto cleanup;
    }

    name = qk_var_name(var);
    if (!(name != NULL && strcmp(name, "a") == 0)) {
        fprintf(stderr, "Expected var name 'a', got '%s'\n", name ? name : "(null)");
        result = EqualityError;
        goto cleanup;
    }
    QkExprTypeInfo type_info = qk_var_type_info(var);
    if (!(type_info.ty == QkExprType_Uint && type_info.width == 8)) {
        fprintf(stderr, "Expected var type uint[8], got ty=%d width=%u\n", type_info.ty,
                type_info.width);
        result = EqualityError;
        goto cleanup;
    }

    // A NULL name is rejected.
    QkVar *rejected = qk_var_new(NULL, uint_ty);
    if (rejected != NULL) {
        fprintf(stderr, "Expected NULL from qk_var_new with a NULL name, got a var\n");
        qk_var_free(rejected);
        result = EqualityError;
        goto cleanup;
    }

    // A uint[0] var is not rejected.
    QkExprTypeInfo uint0_ty = {QkExprType_Uint, 0};
    QkVar *uint0_var = qk_var_new("b", uint0_ty);
    if (uint0_var == NULL) {
        fprintf(stderr, "Expected a uint[0] var from qk_var_new, got NULL\n");
        result = NullptrError;
        goto cleanup;
    }
    type_info = qk_var_type_info(uint0_var);
    qk_var_free(uint0_var);
    if (!(type_info.ty == QkExprType_Uint && type_info.width == 0)) {
        fprintf(stderr, "Expected var type uint[0], got ty=%d width=%u\n", type_info.ty,
                type_info.width);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_str_free(name);
    qk_var_free(var);
    return result;
}

/*
 * Test constructing standalone stretches.
 */
static int test_stretch_new(void) {
    enum TestResult result = Ok;
    char *name = NULL;

    QkStretch *stretch = qk_stretch_new("s");
    if (stretch == NULL) {
        fprintf(stderr, "Expected a stretch from qk_stretch_new, got NULL\n");
        result = NullptrError;
        goto cleanup;
    }

    name = qk_stretch_name(stretch);
    if (!(name != NULL && strcmp(name, "s") == 0)) {
        fprintf(stderr, "Expected stretch name 's', got '%s'\n", name ? name : "(null)");
        result = EqualityError;
        goto cleanup;
    }

    // A NULL name is rejected.
    QkStretch *rejected = qk_stretch_new(NULL);
    if (rejected != NULL) {
        fprintf(stderr, "Expected NULL from qk_stretch_new with a NULL name, got a stretch\n");
        qk_stretch_free(rejected);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_str_free(name);
    qk_stretch_free(stretch);
    return result;
}

/*
 * Test constructing values, and reading them back through the accessors.
 */
static int test_value_new(void) {
    enum TestResult result = Ok;
    QkValue *value = NULL;

    // Duration, in both arms of the `QkDurationValue` union:
    value = qk_value_new_duration((QkDurationInfo){QkDurationType_Ns, {.time = 100.0}});
    QkExprTypeInfo type_info = qk_value_type_info(value);
    QkDurationInfo duration = qk_value_duration_info(value);
    if (!(type_info.ty == QkExprType_Duration && duration.ty == QkDurationType_Ns &&
          duration.value.time == 100.0)) {
        fprintf(stderr, "Expected duration value 100ns, got ty=%d duration_ty=%d time=%f\n",
                type_info.ty, duration.ty, duration.value.time);
        result = EqualityError;
        goto cleanup;
    }
    qk_value_free(value);
    value = qk_value_new_duration((QkDurationInfo){QkDurationType_Dt, {.dt = 42}});
    duration = qk_value_duration_info(value);
    if (!(duration.ty == QkDurationType_Dt && duration.value.dt == 42)) {
        fprintf(stderr, "Expected duration value 42 dt, got duration_ty=%d dt=%" PRId64 "\n",
                duration.ty, duration.value.dt);
        result = EqualityError;
        goto cleanup;
    }
    qk_value_free(value);

    // Float:
    value = qk_value_new_float(1.5);
    type_info = qk_value_type_info(value);
    if (!(type_info.ty == QkExprType_Float && qk_value_float(value) == 1.5)) {
        fprintf(stderr, "Expected float value 1.5, got ty=%d value=%f\n", type_info.ty,
                qk_value_float(value));
        result = EqualityError;
        goto cleanup;
    }
    qk_value_free(value);

    // Uint:
    value = qk_value_new_uint(5, 8);
    type_info = qk_value_type_info(value);
    if (!(type_info.ty == QkExprType_Uint && type_info.width == 8 && qk_value_uint(value) == 5)) {
        fprintf(stderr, "Expected uint[8] value 5, got ty=%d width=%u value=%" PRIu64 "\n",
                type_info.ty, type_info.width, qk_value_uint(value));
        result = EqualityError;
        goto cleanup;
    }
    qk_value_free(value);

    value = qk_value_new_bool(true);
    type_info = qk_value_type_info(value);
    if (!(type_info.ty == QkExprType_Bool && qk_value_bool(value) == true)) {
        fprintf(stderr, "Expected bool value true, got ty=%d value=%d\n", type_info.ty,
                qk_value_bool(value));
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_value_free(value);
    return result;
}

/*
 * Test that a `QkBigUint` roundtrips through `qk_value_new_biguint` and `qk_value_biguint`.
 */
static int check_value_new_biguint(const char *label, QkBigUint uint, uint32_t bit_width) {
    enum TestResult result = Ok;

    QkValue *value = qk_value_new_biguint(uint, bit_width);
    QkExprTypeInfo type_info = qk_value_type_info(value);
    QkBigUint roundtrip = qk_value_biguint(value);

    if (!(type_info.ty == QkExprType_Uint && type_info.width == bit_width)) {
        fprintf(stderr, "[%s] Expected type uint[%u], got ty=%d width=%u\n", label, bit_width,
                type_info.ty, type_info.width);
        result = EqualityError;
    } else if (!biguint_eq(uint, roundtrip)) {
        fprintf(stderr, "[%s] Expected the BigUint to roundtrip unchanged, got:\n", label);
        biguint_debug_print(&uint, "expected");
        biguint_debug_print(&roundtrip, "actual");
        result = EqualityError;
    }

    qk_biguint_clear(&roundtrip);
    qk_value_free(value);
    return result;
}

static int test_value_new_biguint(void) {
    enum TestResult result = Ok;
    uint64_t limbs[3] = {0x0807060504030201, 0xFFFFFFFFFFFFFFFF, 0x778899AABBCCDDEE};

    // Zero, in the same form `qk_value_biguint` returns it.
    result = check_value_new_biguint("zero", (QkBigUint){NULL, 0}, 64);
    if (result != Ok)
        return result;
    result = check_value_new_biguint("one_limb", (QkBigUint){limbs, 1}, 64);
    if (result != Ok)
        return result;
    result = check_value_new_biguint("three_limbs", (QkBigUint){limbs, 3}, 192);
    if (result != Ok)
        return result;
    result = check_value_new_biguint("wider_than_limbs", (QkBigUint){limbs, 2}, 200);
    if (result != Ok)
        return result;

    // The bit width is not validated: a zero width, and an integer that does not fit, are both
    // stored as given.
    result = check_value_new_biguint("zero_width", (QkBigUint){limbs, 3}, 0);
    if (result != Ok)
        return result;
    result = check_value_new_biguint("too_narrow", (QkBigUint){limbs, 3}, 8);
    if (result != Ok)
        return result;

    // The limbs are copied, so the input can be modified afterwards.
    QkValue *value = qk_value_new_biguint((QkBigUint){limbs, 1}, 64);
    limbs[0] = 0;
    if (qk_value_uint(value) != 0x0807060504030201) {
        fprintf(stderr,
                "Expected 0x0807060504030201 after editing the input, got 0x%016" PRIx64 "\n",
                qk_value_uint(value));
        result = EqualityError;
    }
    qk_value_free(value);

    return result;
}

static bool type_info_eq(QkExprTypeInfo a, QkExprTypeInfo b) {
    if (a.ty != b.ty) {
        return false;
    }
    switch ((enum QkExprType)a.ty) {
    case QkExprType_Bool:
    case QkExprType_Duration:
    case QkExprType_Float:
        // `width` is ignored for these types.
        return true;
    case QkExprType_Uint:
        return a.width == b.width;
    }
    // A new type was added: decide whether it uses `width` and add it to the right case.
    fprintf(stderr, "type_info_eq: unhandled QkExprType %d\n", (int)a.ty);
    abort();
}

/*
 * Test lifting terminals into expressions. The terminals are copied, so they stay usable, and
 * the copies keep their identity, as checked through a circuit.
 */
static int test_expr_from_terminals(void) {
    enum TestResult result = Ok;

    QkExprTypeInfo uint8 = {QkExprType_Uint, 8};
    QkVar *var = qk_var_new("a", uint8);
    QkStretch *stretch = qk_stretch_new("s");
    QkValue *value = qk_value_new_uint(5, 8);

    QkExprNode *var_expr = qk_expr_from_var(var);
    QkExprNode *stretch_expr = qk_expr_from_stretch(stretch);
    QkExprNode *value_expr = qk_expr_from_value(value);

    QkCircuit *qc = qk_circuit_new(0, 0);
    char *name = NULL;

    uint32_t var_idx = 0, stretch_idx = 0;
    if (!(qk_circuit_add_var(qc, var, QkVarScope_Input, &var_idx) == QkExitCode_Success &&
          qk_circuit_add_stretch(qc, stretch, QkStretchScope_Declare, &stretch_idx) ==
              QkExitCode_Success)) {
        fprintf(stderr, "Failed to add var or stretch to circuit\n");
        result = RuntimeError;
        goto cleanup;
    }

    // Var:
    if (qk_expr_kind(var_expr) != QkExprNodeKind_Var) {
        fprintf(stderr, "Expected var kind, got %d\n", qk_expr_kind(var_expr));
        result = EqualityError;
        goto cleanup;
    }

    const QkVar *inner_var = qk_expr_as_var(var_expr);
    name = qk_var_name(inner_var);
    if (!(inner_var != var && strcmp(name, "a") == 0 &&
          type_info_eq(qk_var_type_info(inner_var), uint8) &&
          qk_circuit_var_index(qc, inner_var) == var_idx)) {
        fprintf(stderr, "Expected a distinct copy of var 'a' (uint[8], index %u), got '%s'\n",
                var_idx, name);
        result = EqualityError;
        goto cleanup;
    }
    qk_str_free(name);
    name = NULL;

    // Stretch:
    if (qk_expr_kind(stretch_expr) != QkExprNodeKind_Stretch) {
        fprintf(stderr, "Expected stretch kind, got %d\n", qk_expr_kind(stretch_expr));
        result = EqualityError;
        goto cleanup;
    }

    const QkStretch *inner_stretch = qk_expr_as_stretch(stretch_expr);
    name = qk_stretch_name(inner_stretch);
    if (!(inner_stretch != stretch && strcmp(name, "s") == 0 &&
          qk_circuit_stretch_index(qc, inner_stretch) == stretch_idx)) {
        fprintf(stderr, "Expected a distinct copy of stretch 's' (index %u), got '%s'\n",
                stretch_idx, name);
        result = EqualityError;
        goto cleanup;
    }

    // Value:
    if (qk_expr_kind(value_expr) != QkExprNodeKind_Value) {
        fprintf(stderr, "Expected value kind, got %d\n", qk_expr_kind(value_expr));
        result = EqualityError;
        goto cleanup;
    }

    const QkValue *inner_value = qk_expr_as_value(value_expr);
    if (!(inner_value != value && type_info_eq(qk_value_type_info(inner_value), uint8) &&
          qk_value_uint(inner_value) == 5)) {
        fprintf(stderr, "Expected a distinct copy of uint[8] value 5\n");
        result = EqualityError;
        goto cleanup;
    }

    // The originals are still usable after the expressions are freed.
    qk_expr_free(var_expr);
    qk_expr_free(stretch_expr);
    qk_expr_free(value_expr);
    var_expr = stretch_expr = value_expr = NULL;
    if (!(qk_value_uint(value) == 5 && qk_circuit_var_index(qc, var) == var_idx &&
          qk_circuit_stretch_index(qc, stretch) == stretch_idx)) {
        fprintf(stderr, "Originals changed after freeing the expressions\n");
        result = EqualityError;
    }

cleanup:
    qk_str_free(name);
    qk_expr_free(var_expr);
    qk_expr_free(stretch_expr);
    qk_expr_free(value_expr);
    qk_circuit_free(qc);
    qk_value_free(value);
    qk_stretch_free(stretch);
    qk_var_free(var);
    return result;
}

/*
 * Test creation and inspection of wrapping-variables.
 */
static int test_wrapping_variables(void) {
    QkCircuit *circuit = qk_circuit_new(0, 1);
    QkClassicalRegister *creg = qk_classical_register_new(2, "cr");
    qk_circuit_add_classical_register(circuit, creg);

    int result = Ok;
    char *creg_name = NULL;
    char *ref_name = NULL;

    QkExprNode *valid_expr_var = qk_expr_from_classical_bit(circuit, 0);
    if (valid_expr_var == NULL) {
        fprintf(stderr,
                "Expected qk_expr_from_classical_bit to succeed for a valid bit index, got NULL\n");
        result = NullptrError;
        goto cleanup;
    }

    const QkVar *var = qk_expr_as_var(valid_expr_var);
    if (qk_var_kind(var) != QkVarKind_Bit) {
        fprintf(stderr, "Expected a Bit variable for a circuit bit, got kind %d\n",
                (int)qk_var_kind(var));
        result = EqualityError;
        goto cleanup;
    }

    if (qk_var_clbit(var, circuit) != 0) {
        fprintf(stderr, "Expected the variable to wrap clbit 0, got %u\n",
                (unsigned)qk_var_clbit(var, circuit));
        result = EqualityError;
        goto cleanup;
    }

    QkExprTypeInfo var_type_info = qk_var_type_info(var);
    if (var_type_info.ty != QkExprType_Bool) {
        fprintf(stderr, "Expected a circuit bit variable to have type Bool, got %d\n",
                (int)var_type_info.ty);
        result = EqualityError;
        goto cleanup;
    }

    QkExprNode *should_be_null =
        qk_expr_from_classical_bit(circuit, qk_circuit_num_clbits(circuit));
    if (should_be_null != NULL) {
        fprintf(stderr, "Expected NULL for an out-of-range bit index, got a non-NULL expression\n");
        result = EqualityError;
        qk_expr_free(should_be_null);
        goto cleanup;
    }

    qk_expr_free(valid_expr_var);
    valid_expr_var = qk_expr_from_classical_register(creg);
    if (valid_expr_var == NULL) {
        fprintf(stderr, "Expected qk_expr_from_classical_register to succeed, got NULL\n");
        result = NullptrError;
        goto cleanup;
    }

    var = qk_expr_as_var(valid_expr_var);
    if (qk_var_kind(var) != QkVarKind_Register) {
        fprintf(stderr, "Expected a Register variable for a classical register, got kind %d\n",
                (int)qk_var_kind(var));
        result = EqualityError;
        goto cleanup;
    }

    var_type_info = qk_var_type_info(var);
    if (var_type_info.ty != QkExprType_Uint ||
        var_type_info.width != qk_classical_register_num_bits(creg)) {
        fprintf(stderr,
                "Expected a register variable of type Uint with width %zu, got type %d with "
                "width %" PRIu32 "\n",
                qk_classical_register_num_bits(creg), (int)var_type_info.ty, var_type_info.width);
        result = EqualityError;
        goto cleanup;
    }

    const QkClassicalRegister *reg_ref = qk_var_register(var);
    creg_name = qk_classical_register_name(creg);
    ref_name = qk_classical_register_name(reg_ref);

    if (strcmp(creg_name, ref_name)) {
        fprintf(stderr, "Expected the wrapped register to be named '%s', got '%s'\n", creg_name,
                ref_name);
        result = EqualityError;
        goto cleanup;
    }

    if (qk_classical_register_num_bits(creg) != qk_classical_register_num_bits(reg_ref)) {
        fprintf(stderr, "Expected the wrapped register to have %zu bits, got %zu\n",
                qk_classical_register_num_bits(creg), qk_classical_register_num_bits(reg_ref));
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_circuit_free(circuit);
    qk_expr_free(valid_expr_var);
    qk_classical_register_free(creg);
    qk_str_free(creg_name);
    qk_str_free(ref_name);

    return result;
}

/*
 * Test that `qk_expr_new_unary` stores the operator, operand, type, and `constant` flag as given.
 */
static int test_expr_new_unary(void) {
    enum TestResult result = Ok;
    QkExprTypeInfo uint8 = {QkExprType_Uint, 8};
    QkVar *a = qk_var_new("a", uint8);
    QkExprNode *expr = NULL;
    QkExprNode *non_const = NULL;

    // ~a
    expr = qk_expr_new_unary(QkUnaryOpType_BitNot, qk_expr_from_var(a), uint8, true);
    QkUnaryExprInfo info = qk_expr_unary_info(expr);
    if (!(info.op == QkUnaryOpType_BitNot && qk_expr_kind(info.operand) == QkExprNodeKind_Var &&
          type_info_eq(qk_var_type_info(qk_expr_as_var(info.operand)), uint8) &&
          type_info_eq(info.ty, uint8) && info.constant)) {
        fprintf(stderr, "Unexpected unary info\n");
        result = EqualityError;
        goto cleanup;
    }

    non_const = qk_expr_new_unary(QkUnaryOpType_BitNot, qk_expr_from_var(a), uint8, false);
    if (qk_expr_unary_info(non_const).constant) {
        fprintf(stderr, "Expected a non-constant unary expression\n");
        result = EqualityError;
    }

cleanup:
    qk_expr_free(non_const);
    qk_expr_free(expr);
    qk_var_free(a);
    return result;
}

/*
 * Test that `qk_expr_new_binary` stores the operator, operands, type, and `constant` flag as
 * given.
 */
static int test_expr_new_binary(void) {
    enum TestResult result = Ok;
    QkExprTypeInfo uint8 = {QkExprType_Uint, 8};
    QkVar *a = qk_var_new("a", uint8);
    QkValue *five = qk_value_new_uint(5, 8);
    QkExprNode *expr = NULL;
    QkExprNode *non_const = NULL;

    // a + 5
    expr = qk_expr_new_binary(QkBinaryOpType_Add, qk_expr_from_var(a), qk_expr_from_value(five),
                              uint8, true);
    QkBinaryExprInfo info = qk_expr_binary_info(expr);

    if (!(info.op == QkBinaryOpType_Add && qk_expr_kind(info.left) == QkExprNodeKind_Var &&
          qk_expr_kind(info.right) == QkExprNodeKind_Value &&
          qk_value_uint(qk_expr_as_value(info.right)) == 5 && type_info_eq(info.ty, uint8) &&
          info.constant)) {
        fprintf(stderr, "Unexpected binary info\n");
        result = EqualityError;
        goto cleanup;
    }

    non_const = qk_expr_new_binary(QkBinaryOpType_Add, qk_expr_from_var(a),
                                   qk_expr_from_value(five), uint8, false);
    if (qk_expr_binary_info(non_const).constant) {
        fprintf(stderr, "Expected a non-constant binary expression\n");
        result = EqualityError;
    }

cleanup:
    qk_expr_free(non_const);
    qk_expr_free(expr);
    qk_value_free(five);
    qk_var_free(a);
    return result;
}

/*
 * Test that `qk_expr_new_cast` stores the operand, type, and the `constant` and `implicit` flags as
 * given. The flags are independent, so each is set without the other.
 */
static int test_expr_new_cast(void) {
    enum TestResult result = Ok;
    QkExprTypeInfo uint8 = {QkExprType_Uint, 8};
    QkExprTypeInfo boolean = {QkExprType_Bool, 0};
    QkVar *a = qk_var_new("a", uint8);
    QkExprNode *constant = NULL;
    QkExprNode *implicit = NULL;

    // (bool)a
    constant = qk_expr_new_cast(qk_expr_from_var(a), boolean, true, false);
    QkCastExprInfo info = qk_expr_cast_info(constant);

    if (!(qk_expr_kind(info.operand) == QkExprNodeKind_Var &&
          type_info_eq(qk_var_type_info(qk_expr_as_var(info.operand)), uint8) &&
          type_info_eq(info.ty, boolean) && info.constant && !info.implicit)) {
        fprintf(stderr, "Unexpected constant cast info\n");
        result = EqualityError;
        goto cleanup;
    }

    implicit = qk_expr_new_cast(qk_expr_from_var(a), boolean, false, true);
    info = qk_expr_cast_info(implicit);
    if (!(!info.constant && info.implicit)) {
        fprintf(stderr, "Unexpected implicit cast info\n");
        result = EqualityError;
    }

cleanup:
    qk_expr_free(implicit);
    qk_expr_free(constant);
    qk_var_free(a);
    return result;
}

/*
 * Test that `qk_expr_new_index` stores the target, index, type, and `constant` flag as given.
 */
static int test_expr_new_index(void) {
    enum TestResult result = Ok;
    QkExprTypeInfo uint8 = {QkExprType_Uint, 8};
    QkExprTypeInfo uint3 = {QkExprType_Uint, 3};
    QkExprTypeInfo boolean = {QkExprType_Bool, 0};
    QkVar *a = qk_var_new("a", uint8);
    QkVar *i = qk_var_new("i", uint3);
    QkExprNode *expr = NULL;
    QkExprNode *non_const = NULL;

    // a[i]
    expr = qk_expr_new_index(qk_expr_from_var(a), qk_expr_from_var(i), boolean, true);
    QkIndexExprInfo info = qk_expr_index_info(expr);
    if (!(qk_expr_kind(info.target) == QkExprNodeKind_Var &&
          type_info_eq(qk_var_type_info(qk_expr_as_var(info.target)), uint8) &&
          qk_expr_kind(info.index) == QkExprNodeKind_Var &&
          type_info_eq(qk_var_type_info(qk_expr_as_var(info.index)), uint3) &&
          type_info_eq(info.ty, boolean) && info.constant)) {
        fprintf(stderr, "Unexpected index info\n");
        result = EqualityError;
        goto cleanup;
    }

    non_const = qk_expr_new_index(qk_expr_from_var(a), qk_expr_from_var(i), boolean, false);
    if (qk_expr_index_info(non_const).constant) {
        fprintf(stderr, "Expected a non-constant index expression\n");
        result = EqualityError;
    }

cleanup:
    qk_expr_free(non_const);
    qk_expr_free(expr);
    qk_var_free(i);
    qk_var_free(a);
    return result;
}

/*
 * Test that `qk_expr_copy` makes an independent deep copy, which can be used to reuse a
 * sub-expression, and that copying a borrowed sub-expression works.
 */
static int test_expr_copy(void) {
    enum TestResult result = Ok;
    QkExprTypeInfo uint8 = {QkExprType_Uint, 8};
    QkVar *var = qk_var_new("a", uint8);
    QkValue *five = qk_value_new_uint(5, 8);
    QkCircuit *qc = qk_circuit_new(0, 0);
    QkExprNode *sub_copy = NULL;
    QkExprNode *product = NULL;
    uint32_t var_idx = 0;

    if (qk_circuit_add_var(qc, var, QkVarScope_Input, &var_idx) != QkExitCode_Success) {
        fprintf(stderr, "Failed to add var to circuit\n");
        result = RuntimeError;
        goto cleanup;
    }

    // (a + 5) * (a + 5)
    QkExprNode *sum = qk_expr_new_binary(QkBinaryOpType_Add, qk_expr_from_var(var),
                                         qk_expr_from_value(five), uint8, false);
    QkExprNode *sum_copy = qk_expr_copy(sum);
    product = qk_expr_new_binary(QkBinaryOpType_Mul, sum, sum_copy, uint8, false);

    // `sum` and `sum_copy` are now owned by `product`, so read them back through it. The copy is
    // deep: its children are separate nodes, with the same contents.
    QkBinaryExprInfo info = qk_expr_binary_info(product);
    QkBinaryExprInfo left = qk_expr_binary_info(info.left);
    QkBinaryExprInfo right = qk_expr_binary_info(info.right);

    if (!(left.left != right.left && left.right != right.right && left.op == QkBinaryOpType_Add &&
          right.op == QkBinaryOpType_Add &&
          qk_circuit_var_index(qc, qk_expr_as_var(right.left)) == var_idx &&
          qk_value_uint(qk_expr_as_value(right.right)) == 5 && type_info_eq(right.ty, uint8) &&
          !right.constant)) {
        fprintf(stderr, "Expected the copy to be a deep copy with equal contents\n");
        result = EqualityError;
        goto cleanup;
    }

    // Copy a borrowed sub-expression, then free the tree it was borrowed from.
    sub_copy = qk_expr_copy(info.right);
    qk_expr_free(product);
    product = NULL;
    QkBinaryExprInfo sub_info = qk_expr_binary_info(sub_copy);

    if (!(sub_info.op == QkBinaryOpType_Add &&
          qk_circuit_var_index(qc, qk_expr_as_var(sub_info.left)) == var_idx &&
          qk_value_uint(qk_expr_as_value(sub_info.right)) == 5)) {
        fprintf(stderr, "Expected the sub-expression copy to outlive its source\n");
        result = EqualityError;
    }

cleanup:
    qk_expr_free(sub_copy);
    qk_expr_free(product);
    qk_circuit_free(qc);
    qk_value_free(five);
    qk_var_free(var);
    return result;
}

int test_classical_expr(void) {
    int num_failed = 0;

    num_failed += RUN_TEST(test_expr_info_structs);
    num_failed += RUN_TEST(test_op_types_roundtrip);
    num_failed += RUN_TEST(test_expr_kind_and_type);
    num_failed += RUN_TEST(test_expr_var);
    num_failed += RUN_TEST(test_expr_stretch);
    num_failed += RUN_TEST(test_expr_value);
    num_failed += RUN_TEST(test_expr_value_biguint);
    num_failed += RUN_TEST(test_var_new);
    num_failed += RUN_TEST(test_stretch_new);
    num_failed += RUN_TEST(test_value_new);
    num_failed += RUN_TEST(test_value_new_biguint);
    num_failed += RUN_TEST(test_expr_from_terminals);
    num_failed += RUN_TEST(test_wrapping_variables);
    num_failed += RUN_TEST(test_expr_new_unary);
    num_failed += RUN_TEST(test_expr_new_binary);
    num_failed += RUN_TEST(test_expr_new_cast);
    num_failed += RUN_TEST(test_expr_new_index);
    num_failed += RUN_TEST(test_expr_copy);

    fflush(stderr);
    fprintf(stderr, "=== Number of failed subtests: %i\n", num_failed);

    return num_failed;
}
