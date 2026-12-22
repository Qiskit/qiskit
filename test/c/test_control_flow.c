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
#include <math.h>
#include <qiskit.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// TODO: remove these forward declarations
// These are used for generating classical expressions for testing. They are non-public C API
// functions which should be removed once we have C API for generating classical expressions.
QkExprNode *inner_test_value(QkExprType, bool, QkDurationInfo, double, uint64_t);

// TODO: remove this forward declaration once the C API can add input variables to a circuit.
bool inner_test_add_input_var(QkCircuit *, const QkVar *);

// TODO: remove this forward declaration
// This is used to generate a circuit with control flow instructions. This a non-public C API
// function which should be removed once we have C API for adding control flow operations.
//
// clang-format off
// The circuit contains these instruction in order:
// | inst  | inst kind        |
// +-------+------------------+---------------------------------------------------------------
// |   0   | Box              | Box mapped to qubits [2,0], clbit [1], duration=0.1s
// |   1   | For Loop         | Loop over [1,2], If-Else(clbit: Break, else: Continue), param
// |   2   | Switch           | Target: ClassicalRegister, 2 Cases and Default
// |   3   | While Loop       | Condition: clbit
// |   4   | While Loop       | Condition: ClassicalRegister
// |   5   | While Loop       | Condition: expression
// |   6   | Switch           | Target: clbit
// |   7   | Switch           | Target: expression
// |   8   | For Loop         | Loop over Range(1, 10, 3), variable loop param
// |   9   | Switch           | Target: ClassicalRegister, condition width 80 bits
// clang-format on
QkCircuit *inner_test_control_flow_circuit();
QkExprNode *inner_test_register_less_than_two(const QkClassicalRegister *);

// Build the body shared by the box tests.
static QkCircuit *build_box_body(void) {
    QkCircuit *body = qk_circuit_new(2, 1);
    uint32_t cx_qubits[2] = {0, 1};
    qk_circuit_gate(body, QkGate_CX, cx_qubits, NULL);
    qk_circuit_measure(body, 0, 0);
    return body;
}

// Build a circuit with a single box. Returns NULL if appending the box fails.
static QkCircuit *build_box_circuit_duration_info(const QkDurationInfo *duration) {
    QkCircuit *circuit = qk_circuit_new(3, 3);
    uint32_t box_qubits[2] = {2, 0};
    uint32_t box_clbits[1] = {1};

    // The box takes ownership of the body.
    QkExitCode result =
        qk_circuit_box_duration_info(circuit, build_box_body(), box_qubits, box_clbits, duration);
    if (result != QkExitCode_Success) {
        fprintf(stderr, "qk_circuit_box_duration_info failed with exit code %d\n", result);
        qk_circuit_free(circuit);
        return NULL;
    }
    return circuit;
}

// Test a box which is constructed like this in Python
// qc = QuantumCircuit(3,3)
// inner = QuantumCircuit(2,1)
// inner.cx(0,1)
// inner.measure(0,0)
// qc.box(inner, [2,0], [1], duration=0.1, unit='s')
static int test_box_and_bit_mapping(void) {
    int result = Ok;
    QkDurationInfo duration = {QkDurationType_S, {.time = 0.1}};
    QkCircuit *circuit = build_box_circuit_duration_info(&duration);

    if (circuit == NULL) {
        return RuntimeError;
    }

    QkControlFlowInstruction *cf_inst = NULL;

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get control flow instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_Box) {
        fprintf(stderr, "Expected Box, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 1) {
        fprintf(stderr, "Expected 1 block for Box, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

    const QkCircuit *block_circuit = qk_control_flow_block_circuit(cf_inst, 0);
    if (block_circuit == NULL) {
        fprintf(stderr, "Failed to get block circuit at index 0\n");
        result = NullptrError;
        goto cleanup;
    }

    uint32_t num_qubits = qk_circuit_num_qubits(block_circuit);
    if (num_qubits != 2) {
        fprintf(stderr, "Expected 2 qubits in block circuit, got %u\n", num_qubits);
        result = EqualityError;
        goto cleanup;
    }

    const uint32_t *qubit_mapping = qk_control_flow_qubit_map(cf_inst);
    if (qubit_mapping == NULL) {
        fprintf(stderr, "Failed to get qubit mapping\n");
        result = NullptrError;
        goto cleanup;
    }

    if (qubit_mapping[0] != 2) {
        fprintf(stderr, "Expected qubit_mapping[0] == 2, got %u\n", qubit_mapping[0]);
        result = EqualityError;
        goto cleanup;
    }

    if (qubit_mapping[1] != 0) {
        fprintf(stderr, "Expected qubit_mapping[1] == 0, got %u\n", qubit_mapping[1]);
        result = EqualityError;
        goto cleanup;
    }

    uint32_t num_clbits = qk_circuit_num_clbits(block_circuit);
    if (num_clbits != 1) {
        fprintf(stderr, "Expected 1 clbit in block circuit, got %u\n", num_clbits);
        result = EqualityError;
        goto cleanup;
    }

    const uint32_t *clbit_mapping = qk_control_flow_clbit_map(cf_inst);
    if (clbit_mapping == NULL) {
        fprintf(stderr, "Failed to get clbit mapping\n");
        result = NullptrError;
        goto cleanup;
    }

    if (clbit_mapping[0] != 1) {
        fprintf(stderr, "Expected clbit_mapping[0] == 1, got %u\n", clbit_mapping[0]);
        result = EqualityError;
        goto cleanup;
    }

    QkBoxDurationKind duration_kind = qk_control_flow_box_duration_kind(cf_inst);
    if (duration_kind != QkBoxDurationKind_Duration) {
        fprintf(stderr, "Expected QkBoxDurationKind_Duration, got %d\n", duration_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkDurationInfo duration_info = qk_control_flow_box_duration_val_info(cf_inst);
    if (duration_info.ty != QkDurationType_S) {
        fprintf(stderr, "Expected QkDurationType_S, got %d\n", duration_info.ty);
        result = EqualityError;
        goto cleanup;
    }

    if (duration_info.value.time != 0.1) {
        fprintf(stderr, "Expected duration value 0.1, got %f\n", duration_info.value.time);
        result = EqualityError;
        goto cleanup;
    }

    QkCircuitInstruction body_inst;
    qk_circuit_get_instruction(block_circuit, 0, &body_inst);
    bool cx_ok = strcmp(body_inst.name, "cx") == 0 && body_inst.num_qubits == 2 &&
                 body_inst.qubits[0] == 0 && body_inst.qubits[1] == 1;
    qk_circuit_instruction_clear(&body_inst);
    if (!cx_ok) {
        fprintf(stderr, "Expected the block circuit to begin with cx on qubits [0, 1]\n");
        result = EqualityError;
        goto cleanup;
    }

    qk_circuit_get_instruction(block_circuit, 1, &body_inst);
    bool measure_ok = strcmp(body_inst.name, "measure") == 0 && body_inst.num_qubits == 1 &&
                      body_inst.qubits[0] == 0 && body_inst.num_clbits == 1 &&
                      body_inst.clbits[0] == 0;
    qk_circuit_instruction_clear(&body_inst);
    if (!measure_ok) {
        fprintf(stderr, "Expected the block circuit to end with measure of qubit 0 into clbit 0\n");
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Build a circuit with a single box. Returns NULL if appending the box fails.
static QkCircuit *build_box_circuit_expr(QkExprNode *duration_expr) {
    QkCircuit *circuit = qk_circuit_new(3, 3);
    uint32_t box_qubits[2] = {2, 0};
    uint32_t box_clbits[1] = {1};

    // The box takes ownership of the body and duration.
    QkExitCode result = qk_circuit_box_duration_expr(circuit, build_box_body(), box_qubits,
                                                     box_clbits, duration_expr);
    if (result != QkExitCode_Success) {
        fprintf(stderr, "qk_circuit_box_duration_expr failed with exit code %d\n", result);
        qk_circuit_free(circuit);
        return NULL;
    }
    return circuit;
}

// Test that `qk_circuit_box` produces a Box with no duration.
static int test_box_without_duration(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkCircuit *circuit = qk_circuit_new(3, 3);
    uint32_t box_qubits[2] = {2, 0};
    uint32_t box_clbits[1] = {1};

    // The box takes ownership of the body.
    QkExitCode exit_code = qk_circuit_box(circuit, build_box_body(), box_qubits, box_clbits);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "qk_circuit_box failed with exit code %d\n", exit_code);
        result = RuntimeError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get control flow instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkBoxDurationKind duration_kind = qk_control_flow_box_duration_kind(cf_inst);
    if (duration_kind != QkBoxDurationKind_NoDuration) {
        fprintf(stderr, "Expected QkBoxDurationKind_NoDuration, got %d\n", duration_kind);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_control_flow_instruction_free(cf_inst);
    qk_circuit_free(circuit);
    return result;
}

// Test that a Box with a duration as expression reads back correctly.
static int test_box_with_duration_expr(void) {
    int result = Ok;

    QkDurationInfo duration = {QkDurationType_Ns, {.time = 100}};
    QkExprNode *duration_expr = inner_test_value(QkExprType_Duration, true, duration, 0, 0);

    QkCircuit *circuit = build_box_circuit_expr(duration_expr);
    QkControlFlowInstruction *cf_inst = NULL;

    if (circuit == NULL) {
        return RuntimeError;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get control flow instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkBoxDurationKind duration_kind = qk_control_flow_box_duration_kind(cf_inst);
    if (duration_kind != QkBoxDurationKind_Expr) {
        fprintf(stderr, "Expected QkBoxDurationKind_Expr, got %d\n", duration_kind);
        result = EqualityError;
        goto cleanup;
    }

    const QkValue *value = qk_expr_as_value(qk_control_flow_box_duration_expr(cf_inst));

    QkDurationInfo duration_info = qk_value_duration_info(value);
    if (duration_info.ty != QkDurationType_Ns || duration_info.value.time != 100.0) {
        fprintf(stderr, "Expected a duration of 100 ns\n");
        result = EqualityError;
    }

cleanup:
    qk_control_flow_instruction_free(cf_inst);
    qk_circuit_free(circuit);
    return result;
}

// Test that a Box with a duration in `dt` units reads back correctly, i.e. the C equivalent of:
// qc.box(body, [2, 0], [1], duration=100, unit="dt")
static int test_box_duration_dt(void) {
    int result = Ok;
    QkDurationInfo duration = {QkDurationType_Dt, {.dt = 100}};
    QkCircuit *circuit = build_box_circuit_duration_info(&duration);
    QkControlFlowInstruction *cf_inst = NULL;

    if (circuit == NULL) {
        return RuntimeError;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get control flow instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkDurationInfo duration_info = qk_control_flow_box_duration_val_info(cf_inst);
    if (duration_info.ty != QkDurationType_Dt || duration_info.value.dt != 100) {
        fprintf(stderr, "Expected a duration of 100 dt\n");
        result = EqualityError;
    }

cleanup:
    qk_control_flow_instruction_free(cf_inst);
    qk_circuit_free(circuit);
    return result;
}

// Test that `qk_circuit_box` accepts NULL clbits and adds the instruction to the end.
static int test_box_index(void) {
    int result = Ok;
    QkCircuit *circuit = qk_circuit_new(2, 0);
    uint32_t h_qubits[1] = {0};
    qk_circuit_gate(circuit, QkGate_H, h_qubits, NULL);

    QkCircuit *body = qk_circuit_new(1, 0);
    uint32_t box_qubits[1] = {1};
    QkExitCode code = qk_circuit_box(circuit, body, box_qubits, NULL);
    if (code != QkExitCode_Success) {
        fprintf(stderr, "qk_circuit_box failed with exit code %d\n", code);
        result = RuntimeError;
        goto cleanup;
    }

    size_t box_idx = qk_circuit_num_instructions(circuit) - 1;
    QkOperationKind kind = qk_circuit_instruction_kind(circuit, box_idx);
    if (kind != QkOperationKind_ControlFlow) {
        fprintf(stderr, "Expected a control-flow instruction at index %zu, got kind %d\n", box_idx,
                kind);
        result = EqualityError;
    }

cleanup:
    qk_circuit_free(circuit);
    return result;
}

// Test the error codes returned when appending a box fails.
static int test_box_errors(void) {
    int result = Ok;
    QkParam *outer_a = qk_param_new_symbol("a");
    QkParam *inner_a = qk_param_new_symbol("a");
    uint32_t qubits[1] = {0};

    // A parameter in the body whose name clashes with a different one in the outer circuit.
    QkCircuit *circuit = qk_circuit_new(1, 0);
    const QkParam *outer_params[1] = {outer_a};
    qk_circuit_parameterized_gate(circuit, QkGate_RX, qubits, outer_params);

    QkCircuit *body = qk_circuit_new(1, 0);
    const QkParam *inner_params[1] = {inner_a};
    qk_circuit_parameterized_gate(body, QkGate_RX, qubits, inner_params);

    QkExitCode code = qk_circuit_box(circuit, body, qubits, NULL);
    if (code != QkExitCode_ParameterNameConflict) {
        fprintf(stderr, "Expected QkExitCode_ParameterNameConflict, got %d\n", code);
        result = EqualityError;
    }

    qk_circuit_free(circuit);
    qk_param_free(outer_a);
    qk_param_free(inner_a);
    return result;
}

// Build the body shared by the while and if/else tests.
static QkCircuit *build_conditional_body(void) {
    QkCircuit *body = qk_circuit_new(2, 2);
    uint32_t h_qubits[1] = {0};
    qk_circuit_gate(body, QkGate_H, h_qubits, NULL);
    qk_circuit_measure(body, 0, 0);
    qk_circuit_measure(body, 1, 1);
    return body;
}

// Test the error codes returned when appending a while loop fails.
static int test_while_loop_errors(void) {
    int result = Ok;
    QkClassicalRegister *cr = NULL;
    QkExprNode *expr = NULL;
    QkCircuit *circuit = qk_circuit_new(2, 2);
    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};

    QkExitCode exit_code = qk_circuit_while_loop_bit(circuit, body, qubits, clbits, 2, true);
    if (exit_code != QkExitCode_IndexError) {
        fprintf(stderr, "Expected QkExitCode_IndexError, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_instructions = qk_circuit_num_instructions(circuit);
    if (num_instructions != 0) {
        fprintf(
            stderr,
            "Expected no instructions after a failed qk_circuit_while_loop_bit append, got %zu\n",
            num_instructions);
        result = EqualityError;
        goto cleanup;
    }

    cr = qk_classical_register_new(2, "my_register");
    body = build_conditional_body();

    exit_code = qk_circuit_while_loop_reg(circuit, body, qubits, clbits, cr, 3);
    if (exit_code != QkExitCode_RegisterNotFound) {
        fprintf(stderr, "Expected QkExitCode_RegisterNotFound, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    body = build_conditional_body();
    uint64_t limbs[1] = {3};
    QkBigUint value = {limbs, 1};
    exit_code = qk_circuit_while_loop_reg_biguint(circuit, body, qubits, clbits, cr, &value);
    if (exit_code != QkExitCode_RegisterNotFound) {
        fprintf(stderr, "Expected QkExitCode_RegisterNotFound, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    num_instructions = qk_circuit_num_instructions(circuit);
    if (num_instructions != 0) {
        fprintf(stderr,
                "Expected no instructions after a failed qk_circuit_while_loop_reg and "
                "qk_circuit_while_loop_reg_biguint appends, got %zu\n",
                num_instructions);
        result = EqualityError;
        goto cleanup;
    }

    body = build_conditional_body();
    QkDurationInfo unused = {0};
    expr = inner_test_value(QkExprType_Uint, false, unused, 0, 5);
    exit_code = qk_circuit_while_loop_expr(circuit, body, qubits, clbits, expr);
    if (exit_code != QkExitCode_IncompatibleTypes) {
        fprintf(stderr, "Expected QkExitCode_IncompatibleTypes, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    num_instructions = qk_circuit_num_instructions(circuit);
    if (num_instructions != 0) {
        fprintf(
            stderr,
            "Expected no instructions after a failed qk_circuit_while_loop_expr append, got %zu\n",
            num_instructions);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_circuit_free(circuit);
    qk_classical_register_free(cr);
    return result;
}

// Test a for loop which is constructed like this in Python:
// qc = QuantumCircuit(2, 1)
// with qc.for_loop([1,2], loop_parameter=Parameter("x")):
//     qc.h(0)
//     qc.cx(0, 1)
//     qc.measure(0, 0)
//     with qc.if_test((0, True)) as else_:
//         qc.break_loop()
//     with else_:
//         qc.continue_loop()
//     qc.h(0)
static int test_for_nested_break_continue(void) {
    int result = Ok;
    QkCircuit *circuit = inner_test_control_flow_circuit();
    QkControlFlowInstruction *cf_inst = NULL;
    QkControlFlowInstruction *if_inst = NULL;
    QkControlFlowInstruction *break_inst = NULL;
    QkControlFlowInstruction *cont_inst = NULL;

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_ForLoop) {
        fprintf(stderr, "Expected ForLoop, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopCollectionType collection_type = qk_control_flow_loop_collection_type(cf_inst);
    if (collection_type != QkLoopCollectionType_List) {
        fprintf(stderr, "Expected a List collection type, got %u\n", collection_type);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopElements loop_elements = qk_control_flow_loop_elements(cf_inst);
    if (loop_elements.len != 2) {
        fprintf(stderr, "Expected 2 loop elements, got %zu\n", loop_elements.len);
        result = EqualityError;
        goto cleanup;
    }

    if (loop_elements.elements == NULL) {
        fprintf(stderr, "Failed to get loop elements pointer\n");
        result = NullptrError;
        goto cleanup;
    }

    for (size_t i = 0; i < loop_elements.len; i++) {
        if (loop_elements.elements[i] != (ptrdiff_t)i + 1) {
            fprintf(stderr, "Expected loop_elements.elements[%zu] == %zu, got %td\n", i, i + 1,
                    loop_elements.elements[i]);
            result = EqualityError;
            goto cleanup;
        }
    }

    size_t num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 1) {
        fprintf(stderr, "Expected 1 block for ForLoop, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

    const QkCircuit *for_block = qk_control_flow_block_circuit(cf_inst, 0);
    if (for_block == NULL) {
        fprintf(stderr, "Failed to get for loop block circuit\n");
        result = NullptrError;
        goto cleanup;
    }

    size_t num_instructions = qk_circuit_num_instructions(for_block);
    if (num_instructions != 5) {
        fprintf(stderr, "Expected 5 instructions in for loop block, got %zu\n", num_instructions);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopParamKind param_kind = qk_control_flow_loop_param_kind(cf_inst);
    if (param_kind != QkLoopParamKind_Parameter) {
        fprintf(stderr, "Expected loop parameter kind to be QkLoopParamKind_Parameter, got %d\n",
                param_kind);
        result = EqualityError;
        goto cleanup;
    }

    QkSymbolInfo symbol_info = qk_control_flow_loop_symbol_info(cf_inst);
    if (symbol_info.ty != QkSymbolType_Standalone) {
        fprintf(stderr, "Expected symbol type to be QkSymbolType_Standalone, got %d\n",
                symbol_info.ty);
        result = EqualityError;
        goto cleanup;
    }

    if (symbol_info.name == NULL) {
        fprintf(stderr, "Expected symbol name to be non-NULL, but it is\n");
        result = NullptrError;
        goto cleanup;
    }

    if (strcmp(symbol_info.name, "x") != 0) {
        fprintf(stderr, "Expected symbol name to be 'x', got %s\n", symbol_info.name);
        qk_str_free(symbol_info.name);
        result = EqualityError;
        goto cleanup;
    }
    qk_str_free(symbol_info.name);

    // Get the if-else instruction (4th instruction, index 3)
    if_inst = qk_circuit_get_control_flow_instruction(for_block, 3, cf_inst);
    if (if_inst == NULL) {
        fprintf(stderr, "Failed to get if-else control flow instruction at index 3\n");
        result = NullptrError;
        goto cleanup;
    }

    kind = qk_control_flow_kind(if_inst);
    if (kind != QkControlFlowKind_IfElse) {
        fprintf(stderr, "Expected IfElse, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    num_blocks = qk_control_flow_num_blocks(if_inst);
    if (num_blocks != 2) {
        fprintf(stderr, "Expected 2 blocks for IfElse, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

    // Check the then block contains break_loop
    const QkCircuit *then_block = qk_control_flow_block_circuit(if_inst, 0);
    if (then_block == NULL) {
        fprintf(stderr, "Failed to get then block circuit\n");
        result = NullptrError;
        goto cleanup;
    }

    break_inst = qk_circuit_get_control_flow_instruction(then_block, 0, if_inst);
    if (break_inst == NULL) {
        fprintf(stderr, "Failed to get break_loop instruction from then block\n");
        result = NullptrError;
        goto cleanup;
    }

    kind = qk_control_flow_kind(break_inst);
    if (kind != QkControlFlowKind_BreakLoop) {
        fprintf(stderr, "Expected BreakLoop in then block, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    // Check the else block contains continue_loop
    const QkCircuit *else_block = qk_control_flow_block_circuit(if_inst, 1);
    if (else_block == NULL) {
        fprintf(stderr, "Failed to get else block circuit\n");
        result = NullptrError;
        goto cleanup;
    }

    cont_inst = qk_circuit_get_control_flow_instruction(else_block, 0, if_inst);
    if (cont_inst == NULL) {
        fprintf(stderr, "Failed to get continue_loop instruction from else block\n");
        result = NullptrError;
        goto cleanup;
    }

    kind = qk_control_flow_kind(cont_inst);
    if (kind != QkControlFlowKind_ContinueLoop) {
        fprintf(stderr, "Expected ContinueLoop in else block, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cont_inst != NULL) {
        qk_control_flow_instruction_free(cont_inst);
    }
    if (break_inst != NULL) {
        qk_control_flow_instruction_free(break_inst);
    }
    if (if_inst != NULL) {
        qk_control_flow_instruction_free(if_inst);
    }
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test a switch statement on a classical register which is constructed like this in Python:
// qc = QuantumCircuit(2, 2)
// cr = ClassicalRegister(2, 'cr')
// with qc.switch(cr) as case:
//     with case((1 << 80) - 1):
//         qc.x(0)
//     with case(1, 2, 3):
//         qc.h(1)
//     with case((1 << 64) - 1, case.DEFAULT):
//         qc.y(2)
static int test_switch_case_on_register(void) {
    QkCircuit *circuit = qk_circuit_new(2, 0);
    QkClassicalRegister *creg = qk_classical_register_new(2, "cr");
    qk_circuit_add_classical_register(circuit, creg);

    QkSwitchCaseEntry case_entries[3] = {0};

    QkCircuit *body0 = qk_circuit_new(2, 2);
    qk_circuit_gate(body0, QkGate_X, (uint32_t[]){0}, NULL);
    case_entries[0].big_labels.labels =
        (QkBigUint[]){{(uint64_t[]){UINT64_MAX, (1ULL << 16) - 1}, 2}};
    case_entries[0].big_labels.num_labels = 1;
    case_entries[0].body = body0;

    QkCircuit *body1 = qk_circuit_new(2, 2);
    qk_circuit_gate(body1, QkGate_H, (uint32_t[]){1}, NULL);
    case_entries[1].labels.labels = (uint64_t[]){1, 2, 3};
    case_entries[1].labels.num_labels = 3;
    case_entries[1].body = body1;

    QkCircuit *body2 = qk_circuit_new(2, 2);
    qk_circuit_gate(body2, QkGate_Y, (uint32_t[]){0}, NULL);
    case_entries[2].labels.labels = (uint64_t[]){UINT64_MAX};
    case_entries[2].labels.num_labels = 1;
    case_entries[2].is_default = true;
    case_entries[2].body = body2;

    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;

    QkExitCode exit_code = qk_circuit_switch_reg(circuit, case_entries, 3, (uint32_t[]){0, 1},
                                                 (uint32_t[]){0, 1}, creg);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        qk_classical_register_free(creg);
        goto cleanup;
    }
    qk_classical_register_free(creg);

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get control flow instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_Switch) {
        fprintf(stderr, "Expected Switch, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_cases = qk_control_flow_switch_num_cases(cf_inst);
    if (num_cases != 3) {
        fprintf(stderr, "Expected 3 cases for Switch, got %zu\n", num_cases);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_switch_target_type(cf_inst);
    if (cond_type != QkConditionType_ClReg) {
        fprintf(stderr, "Expected QkConditionType_ClReg, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    const QkClassicalRegister *cond_creg = qk_control_flow_switch_target_register(cf_inst);
    if (cond_creg == NULL) {
        fprintf(stderr, "Failed to get switch target register\n");
        result = NullptrError;
        goto cleanup;
    }

    char *reg_name = qk_classical_register_name(cond_creg);
    if (reg_name == NULL || strcmp(reg_name, "cr")) {
        fprintf(stderr, "Expected register name to be 'cr', got %s\n",
                reg_name ? reg_name : "NULL");
        result = EqualityError;
        qk_str_free(reg_name);
        goto cleanup;
    }
    qk_str_free(reg_name);

    // Test case 0: single label (1<<80) - 1
    uint64_t bit_width = qk_control_flow_switch_case_labels_bit_width(cf_inst, 0);
    if (bit_width <= 64) {
        fprintf(stderr, "Expected label width to be larger than 64 bits, got %" PRIu64 "\n",
                bit_width);
        result = EqualityError;
        goto cleanup;
    }

    // Test case 1: multiple labels (1, 2, 3)
    QkSwitchCaseLabels case_labels = qk_control_flow_switch_case_labels_uint(cf_inst, 1);
    if (case_labels.num_labels != 3) {
        fprintf(stderr, "Expected 3 labels for case 1, got %zu\n", case_labels.num_labels);
        qk_control_flow_switch_case_labels_clear(&case_labels);
        result = EqualityError;
        goto cleanup;
    }

    for (size_t l = 0; l < 3; l++) {
        if (case_labels.labels[l] != l + 1) {
            fprintf(stderr, "Expected label %zu for case 1, got %" PRIu64 "\n", l + 1,
                    case_labels.labels[l]);
            qk_control_flow_switch_case_labels_clear(&case_labels);
            result = EqualityError;
            goto cleanup;
        }
    }
    qk_control_flow_switch_case_labels_clear(&case_labels);

    // Test case 2: A label and DEFAULT ((1<<64)-1, DEFAULT)
    case_labels = qk_control_flow_switch_case_labels_uint(cf_inst, 2);
    if (case_labels.num_labels != 1) {
        fprintf(stderr, "Expected one label for case 2, got %zu\n", case_labels.num_labels);
        qk_control_flow_switch_case_labels_clear(&case_labels);
        result = EqualityError;
        goto cleanup;
    }
    qk_control_flow_switch_case_labels_clear(&case_labels);

    bool is_default = qk_control_flow_switch_is_case_default(cf_inst, 1);
    if (is_default) {
        fprintf(stderr, "Expected case 1 to not be default, but it is\n");
        result = EqualityError;
        goto cleanup;
    }

    is_default = qk_control_flow_switch_is_case_default(cf_inst, 2);
    if (!is_default) {
        fprintf(stderr, "Expected case 2 to be default, but it is not\n");
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test while loop with condition on classical bit:
// qc.while_loop((qc.clbits[1], False), body, [0, 1], [0, 1])
static int test_while_on_bit(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkCircuit *circuit = qk_circuit_new(2, 2);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};
    QkExitCode exit_code = qk_circuit_while_loop_bit(circuit, body, qubits, clbits, 1, false);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get while loop instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_While) {
        fprintf(stderr, "Expected While, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_condition_type(cf_inst);
    if (cond_type != QkConditionType_ClBit) {
        fprintf(stderr, "Expected QkConditionType_ClBit, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionBitInfo bit_info = qk_control_flow_condition_bit_info(cf_inst);
    if (bit_info.clbit != 1) {
        fprintf(stderr, "Expected clbit 1, got %u\n", bit_info.clbit);
        result = EqualityError;
        goto cleanup;
    }

    if (bit_info.condition != false) {
        fprintf(stderr, "Expected condition false, got %d\n", bit_info.condition);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test while loop with condition on classical register:
// qc.while_loop((cr, 7), body, [0, 1], [0, 1])
static int test_while_on_register(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkBigUint cond_val_biguint = {NULL, 0};
    QkCircuit *circuit = qk_circuit_new(2, 0);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkClassicalRegister *cr = qk_classical_register_new(2, "my_register");
    qk_circuit_add_classical_register(circuit, cr);

    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};

    QkExitCode exit_code = qk_circuit_while_loop_reg(circuit, body, qubits, clbits, cr, 7);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get while loop instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_While) {
        fprintf(stderr, "Expected While, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_condition_type(cf_inst);
    if (cond_type != QkConditionType_ClReg) {
        fprintf(stderr, "Expected QkConditionType_ClReg, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    const QkClassicalRegister *reg = qk_control_flow_condition_reg(cf_inst);
    if (reg == NULL) {
        fprintf(stderr, "Expected non-null classical register\n");
        result = NullptrError;
        goto cleanup;
    }

    uint64_t cond_val = qk_control_flow_condition_reg_cond_uint(cf_inst);
    if (cond_val != 7) {
        fprintf(stderr, "Expected condition value 7, got %" PRIu64 "\n", cond_val);
        result = EqualityError;
        goto cleanup;
    }

    cond_val_biguint = qk_control_flow_condition_reg_cond_biguint(cf_inst);
    if (!(cond_val_biguint.num_limbs == 1 && cond_val_biguint.limbs[0] == 7)) {
        fprintf(stderr, "Expected condition value 7, got %" PRIu64 "\n", cond_val);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }

    qk_biguint_clear(&cond_val_biguint);
    qk_classical_register_free(cr);
    qk_circuit_free(circuit);
    return result;
}

// Test while loop with condition on expression:
// qc.while_loop(expr.lift(True), body, [0, 1], [0, 1])
static int test_while_on_expr(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;

    QkCircuit *circuit = qk_circuit_new(2, 2);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkCircuit *body = build_conditional_body();

    QkDurationInfo unused = {0};
    QkExprNode *expr = inner_test_value(QkExprType_Bool, true, unused, 0, 0);
    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};
    QkExitCode exit_code = qk_circuit_while_loop_expr(circuit, body, qubits, clbits, expr);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get while loop instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_While) {
        fprintf(stderr, "Expected While, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_condition_type(cf_inst);
    if (cond_type != QkConditionType_Expr) {
        fprintf(stderr, "Expected QkConditionType_Expr, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    const QkExprNode *ret_expr = qk_control_flow_condition_expr(cf_inst);
    if (ret_expr == NULL) {
        fprintf(stderr, "Expected non-null expression\n");
        result = NullptrError;
        goto cleanup;
    }

    bool expr_val = qk_value_bool(qk_expr_as_value(ret_expr));
    if (!expr_val) {
        fprintf(stderr, "Expected expression true, got %d\n", expr_val);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test a switch statement on a classical bit which is constructed like this in Python:
// with qc.switch(cr[0]) as case:
//     with case(case.DEFAULT):
//         qc.x(0)
static int test_switch_case_on_bit(void) {
    QkCircuit *circuit = qk_circuit_new(1, 1);

    QkCircuit *body0 = qk_circuit_new(1, 1);
    qk_circuit_gate(body0, QkGate_X, (uint32_t[]){0}, NULL);
    QkSwitchCaseEntry case_entry = {.is_default = true, .body = body0};

    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;

    QkExitCode exit_code =
        qk_circuit_switch_bit(circuit, &case_entry, 1, (uint32_t[]){0}, (uint32_t[]){0}, 0);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get switch instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_Switch) {
        fprintf(stderr, "Expected Switch, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_switch_target_type(cf_inst);
    if (cond_type != QkConditionType_ClBit) {
        fprintf(stderr, "Expected QkConditionType_ClBit, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    uint32_t condition_bit = qk_control_flow_switch_target_bit(cf_inst);
    if (condition_bit != 0) {
        fprintf(stderr, "Expected condition bit 0, got %u\n", condition_bit);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test a switch statement on an expression which is constructed like this in Python:
// with qc.switch(expr.less(cr, 2)) as case:
//     with case(case.DEFAULT):
//         qc.y(0)
static int test_switch_case_on_expr(void) {
    QkCircuit *circuit = qk_circuit_new(1, 2);
    QkClassicalRegister *creg = qk_classical_register_new(2, "cr");
    qk_circuit_add_classical_register(circuit, creg);

    QkCircuit *body0 = qk_circuit_new(1, 2);
    qk_circuit_gate(body0, QkGate_Y, (uint32_t[]){0}, NULL);
    QkSwitchCaseEntry case_entry = {.is_default = true, .body = body0};

    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;

    // The switch takes ownership of the expression and the bodies.
    QkExprNode *expr_less = inner_test_register_less_than_two(creg);
    QkExitCode exit_code = qk_circuit_switch_expr(circuit, &case_entry, 1, (uint32_t[]){0},
                                                  (uint32_t[]){0, 1}, expr_less);

    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get switch instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_Switch) {
        fprintf(stderr, "Expected Switch, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_switch_target_type(cf_inst);
    if (cond_type != QkConditionType_Expr) {
        fprintf(stderr, "Expected QkConditionType_Expr, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    const QkExprNode *expr = qk_control_flow_switch_target_expr(cf_inst);
    if (expr == NULL) {
        fprintf(stderr, "Expected non-null expression\n");
        result = NullptrError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    qk_classical_register_free(creg);
    return result;
}

// Test a for loop with a loop variable, constructed like this in Python:
// v = expr.Var.new("v", types.Uint(8))
// body = QuantumCircuit(2, inputs=[v])
// body.cx(0, 1)
// qc = QuantumCircuit(3)
// qc.for_loop(range(1, 10, 3), v, body, [2, 0], [])
static int test_for_loop_over_range(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkCircuit *circuit = qk_circuit_new(3, 0);
    QkCircuit *body = qk_circuit_new(2, 0);

    uint32_t body_qubits[2] = {0, 1};
    QkExprTypeInfo type_info = {QkExprType_Uint, 8};
    QkVar *var = qk_var_new("v", type_info);
    if (!inner_test_add_input_var(body, var)) {
        fprintf(stderr, "Failed to add the loop variable to the body\n");
        result = RuntimeError;
        qk_circuit_free(body);
        body = NULL;
        goto cleanup;
    }

    qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);

    QkLoopParamValue loop_param = {.variable = var};

    uint32_t qubits[2] = {2, 0};

    QkLoopRange range = {.start = 1, .stop = 10, .step = 3};
    QkExitCode exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                                     QkLoopParamKind_Variable, &loop_param);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected the for-loop to be appended, got exit code %u\n", exit_code);
        result = RuntimeError;
        goto cleanup;
    }

    size_t for_loop_idx = qk_circuit_num_instructions(circuit) - 1;
    cf_inst = qk_circuit_get_control_flow_instruction(circuit, for_loop_idx, NULL);

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_ForLoop) {
        fprintf(stderr, "Expected ForLoop, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopCollectionType collection_type = qk_control_flow_loop_collection_type(cf_inst);
    if (collection_type != QkLoopCollectionType_Range) {
        fprintf(stderr, "Expected a Range collection type, got %u\n", collection_type);
        result = EqualityError;
        goto cleanup;
    }

    int64_t start, stop, step;
    qk_control_flow_loop_range(cf_inst, &start, &stop, &step);
    if (start != 1 || stop != 10 || step != 3) {
        fprintf(stderr,
                "Expected a for-loop over Range(1,10,3), got Range(%" PRIi64 ",%" PRIi64 ",%" PRIi64
                ")\n",
                start, stop, step);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopParamKind param_kind = qk_control_flow_loop_param_kind(cf_inst);
    if (param_kind != QkLoopParamKind_Variable) {
        fprintf(stderr, "Expected loop parameter kind to be QkLoopParamKind_Variable, got %d\n",
                param_kind);
        result = EqualityError;
        goto cleanup;
    }

    const QkVar *loop_var = qk_control_flow_loop_variable(cf_inst);
    char *var_name = qk_var_name(loop_var);
    if (strcmp(var_name, "v") != 0) {
        fprintf(stderr, "Expected var name to be v, got %s\n", var_name);
        result = EqualityError;
        qk_str_free(var_name);
        goto cleanup;
    }
    qk_str_free(var_name);

cleanup:
    qk_control_flow_instruction_free(cf_inst);
    qk_var_free(var);
    qk_circuit_free(circuit);
    return result;
}

// Test a for loop over a range with a loop parameter, constructed like this in Python:
// i = Parameter("i")
// body = QuantumCircuit(2)
// body.rx(i, 0)
// body.cx(0, 1)
// qc = QuantumCircuit(3)
// qc.for_loop(range(0, 5, 1), i, body, [2, 0], [])
static int test_build_for_loop_over_range(void) {
    int result = Ok;
    QkCircuit *circuit = qk_circuit_new(3, 0);
    QkParam *param = qk_param_new_symbol("i");
    QkCircuit *body = qk_circuit_new(2, 0);
    QkControlFlowInstruction *cf_inst = NULL;

    uint32_t body_qubits[2] = {0, 1};
    const QkParam *rx_params[1] = {param};
    qk_circuit_parameterized_gate(body, QkGate_RX, body_qubits, rx_params);
    qk_param_free(param);
    qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);

    QkSymbolInfo symbol = {.ty = QkSymbolType_Standalone, .name = "i", .index = 0};
    QkLoopParamValue loop_param = {.symbol = &symbol};

    uint32_t qubits[2] = {2, 0};

    QkLoopRange range = {.start = 0, .stop = 5, .step = 1};
    QkExitCode exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                                     QkLoopParamKind_Parameter, &loop_param);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected the for-loop to be appended, got exit code %u\n", exit_code);
        result = RuntimeError;
        goto cleanup;
    }

    if (qk_circuit_num_instructions(circuit) != 1) {
        fprintf(stderr, "Expected 1 instruction, got %zu\n", qk_circuit_num_instructions(circuit));
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (qk_control_flow_kind(cf_inst) != QkControlFlowKind_ForLoop) {
        fprintf(stderr, "Expected ForLoop, got %u\n", qk_control_flow_kind(cf_inst));
        result = EqualityError;
        goto cleanup;
    }

    const QkCircuit *block = qk_control_flow_block_circuit(cf_inst, 0);
    if (qk_circuit_num_instructions(block) != 2) {
        fprintf(stderr, "Expected the copied body to hold 2 instructions, got %zu\n",
                qk_circuit_num_instructions(block));
        result = EqualityError;
        goto cleanup;
    }

    const uint32_t *qubit_map = qk_control_flow_qubit_map(cf_inst);
    if (qubit_map[0] != 2 || qubit_map[1] != 0) {
        fprintf(stderr, "Expected the body's qubits to map onto [2, 0], got [%u, %u]\n",
                qubit_map[0], qubit_map[1]);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopCollectionType collection_type = qk_control_flow_loop_collection_type(cf_inst);
    if (collection_type != QkLoopCollectionType_Range) {
        fprintf(stderr, "Expected a Range collection type, got %u\n", collection_type);
        result = EqualityError;
        goto cleanup;
    }

    int64_t start, stop, step;
    qk_control_flow_loop_range(cf_inst, &start, &stop, &step);
    if (start != 0 || stop != 5 || step != 1) {
        fprintf(stderr,
                "Expected a for-loop over Range(0,5,1), got Range(%" PRIi64 ",%" PRIi64 ",%" PRIi64
                ")\n",
                start, stop, step);
        result = EqualityError;
        goto cleanup;
    }

    if (qk_control_flow_loop_param_kind(cf_inst) != QkLoopParamKind_Parameter) {
        fprintf(stderr, "Expected loop parameter kind to be QkLoopParamKind_Parameter, got %d\n",
                qk_control_flow_loop_param_kind(cf_inst));
        result = EqualityError;
        goto cleanup;
    }

    QkSymbolInfo symbol_info = qk_control_flow_loop_symbol_info(cf_inst);
    if (strcmp(symbol_info.name, "i") != 0) {
        fprintf(stderr, "Expected loop parameter name to be i, got %s\n", symbol_info.name);
        result = EqualityError;
    }
    qk_str_free(symbol_info.name);

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test a for loop over elements with a loop parameter, constructed like this in Python:
// i = Parameter("i")
// body = QuantumCircuit(2)
// body.rx(i, 0)
// body.cx(0, 1)
// qc = QuantumCircuit(2)
// qc.for_loop([1, 3, 7], i, body, [0, 1], [])
static int test_build_for_loop_over_elements(void) {
    int result = Ok;
    QkCircuit *circuit = qk_circuit_new(2, 0);
    QkParam *param = qk_param_new_symbol("i");
    QkCircuit *body = qk_circuit_new(2, 0);
    QkControlFlowInstruction *cf_inst = NULL;

    uint32_t body_qubits[2] = {0, 1};
    const QkParam *rx_params[1] = {param};
    qk_circuit_parameterized_gate(body, QkGate_RX, body_qubits, rx_params);
    qk_param_free(param);
    qk_circuit_gate(body, QkGate_CX, body_qubits, NULL);

    ptrdiff_t values[3] = {1, 3, 7};
    QkLoopElements elements = {values, 3};
    QkSymbolInfo symbol = {.ty = QkSymbolType_Standalone, .name = "i", .index = 0};
    QkLoopParamValue loop_param = {.symbol = &symbol};

    uint32_t qubits[2] = {0, 1};

    QkExitCode exit_code = qk_circuit_for_loop_elements(circuit, body, qubits, NULL, elements,
                                                        QkLoopParamKind_Parameter, &loop_param);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected the for-loop to be appended, got exit code %u\n", exit_code);
        result = RuntimeError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (qk_control_flow_kind(cf_inst) != QkControlFlowKind_ForLoop) {
        fprintf(stderr, "Expected ForLoop, got %u\n", qk_control_flow_kind(cf_inst));
        result = EqualityError;
        goto cleanup;
    }

    QkLoopCollectionType collection_type = qk_control_flow_loop_collection_type(cf_inst);
    if (collection_type != QkLoopCollectionType_List) {
        fprintf(stderr, "Expected a List collection type, got %u\n", collection_type);
        result = EqualityError;
        goto cleanup;
    }

    QkLoopElements out_elements = qk_control_flow_loop_elements(cf_inst);
    if (out_elements.len != 3 || out_elements.elements[0] != 1 || out_elements.elements[1] != 3 ||
        out_elements.elements[2] != 7) {
        fprintf(stderr, "Expected the loop to iterate over [1, 3, 7]\n");
        result = EqualityError;
        goto cleanup;
    }

    if (qk_control_flow_loop_param_kind(cf_inst) != QkLoopParamKind_Parameter) {
        fprintf(stderr, "Expected loop parameter kind to be QkLoopParamKind_Parameter, got %d\n",
                qk_control_flow_loop_param_kind(cf_inst));
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test a for loop without a loop parameter, so the body's parameter becomes a parameter of the
// outer circuit, constructed like this in Python:
// i = Parameter("i")
// body = QuantumCircuit(2)
// body.rx(i, 0)
// qc = QuantumCircuit(2)
// qc.for_loop([1, 3, 7], None, body, [0, 1], [])
static int test_build_for_loop_without_loop_param(void) {
    int result = Ok;
    QkCircuit *circuit = qk_circuit_new(2, 0);
    QkParam *param = qk_param_new_symbol("i");
    QkCircuit *body = qk_circuit_new(2, 0);
    QkControlFlowInstruction *cf_inst = NULL;

    uint32_t body_qubits[2] = {0, 1};
    const QkParam *rx_params[1] = {param};
    qk_circuit_parameterized_gate(body, QkGate_RX, body_qubits, rx_params);
    qk_param_free(param);

    ptrdiff_t values[3] = {1, 3, 7};
    QkLoopElements elements = {values, 3};
    uint32_t qubits[2] = {0, 1};

    QkExitCode exit_code = qk_circuit_for_loop_elements(circuit, body, qubits, NULL, elements,
                                                        QkLoopParamKind_NoLoopParam, NULL);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected the for-loop to be appended, got exit code %u\n", exit_code);
        result = RuntimeError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (qk_control_flow_loop_param_kind(cf_inst) != QkLoopParamKind_NoLoopParam) {
        fprintf(stderr, "Expected loop parameter kind to be QkLoopParamKind_NoLoopParam, got %d\n",
                qk_control_flow_loop_param_kind(cf_inst));
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_param_symbols(circuit) != 1) {
        fprintf(stderr,
                "Expected the body's parameter to be a parameter of the outer circuit, got %zu\n",
                qk_circuit_num_param_symbols(circuit));
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test the error codes returned for an invalid range or loop parameter.
static int test_build_for_loop_invalid_input(void) {
    int result = Ok;
    QkCircuit *circuit = qk_circuit_new(2, 0);
    QkCircuit *body = qk_circuit_new(2, 0);

    uint32_t qubits[2] = {0, 1};

    QkLoopRange range = {.start = 0, .stop = 5, .step = 0};
    QkExitCode exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                                     QkLoopParamKind_NoLoopParam, NULL);
    if (exit_code != QkExitCode_ZeroLoopStep) {
        fprintf(stderr, "Expected QkExitCode_ZeroLoopStep for a zero step, got exit code %u\n",
                exit_code);
        result = EqualityError;
        goto cleanup;
    }

    range = (QkLoopRange){.start = 0, .stop = 5, .step = 1};
    body = qk_circuit_new(2, 0);
    QkSymbolInfo symbol = {.ty = QkSymbolType_Standalone, .name = "i", .index = 0};
    QkLoopParamValue loop_param = {.symbol = &symbol};
    exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                          QkLoopParamKind_Parameter, &loop_param);
    if (exit_code != QkExitCode_ParameterError) {
        fprintf(
            stderr,
            "Expected QkExitCode_ParameterError for a loop parameter that the body does not use, "
            "got exit code %u\n",
            exit_code);
        result = EqualityError;
        goto cleanup;
    }

    body = qk_circuit_new(2, 0);
    symbol = (QkSymbolInfo){.ty = QkSymbolType_Standalone, .name = "\xff", .index = 0};
    loop_param = (QkLoopParamValue){.symbol = &symbol};
    range = (QkLoopRange){.start = 0, .stop = 5, .step = 1};
    exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                          QkLoopParamKind_Parameter, &loop_param);
    if (exit_code != QkExitCode_CInputError) {
        fprintf(
            stderr,
            "Expected QkExitCode_CInputError for a loop parameter name that is not valid UTF-8, "
            "got exit code %u\n",
            exit_code);
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_instructions(circuit) != 0) {
        fprintf(stderr, "Expected no instruction to be appended, got %zu\n",
                qk_circuit_num_instructions(circuit));
        result = EqualityError;
    }

cleanup:
    qk_circuit_free(circuit);
    return result;
}

// Test the error codes returned for an invalid loop variable.
static int test_build_for_loop_invalid_loop_variable(void) {
    int result = Ok;
    QkCircuit *circuit = qk_circuit_new(3, 0);
    QkCircuit *body = qk_circuit_new(2, 0);

    QkExprTypeInfo type_info = {QkExprType_Bool, 0};
    QkVar *var = qk_var_new("v", type_info);

    QkLoopParamValue loop_param = {.variable = var};
    uint32_t qubits[2] = {2, 0};

    QkLoopRange range = {.start = 0, .stop = 5, .step = 1};
    QkExitCode exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                                     QkLoopParamKind_Variable, &loop_param);
    if (exit_code != QkExitCode_InvalidLoopVariable) {
        fprintf(
            stderr,
            "Expected QkExitCode_InvalidLoopVariable for a bool loop variable, got exit code %u\n",
            exit_code);
        result = EqualityError;
        goto cleanup;
    }

    qk_var_free(var);
    type_info = (QkExprTypeInfo){QkExprType_Uint, 8};
    var = qk_var_new("v", type_info);
    loop_param = (QkLoopParamValue){.variable = var};
    body = qk_circuit_new(2, 0);

    range = (QkLoopRange){.start = 0, .stop = 5, .step = 1};
    exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                          QkLoopParamKind_Variable, &loop_param);
    if (exit_code != QkExitCode_LoopVariableMismatch) {
        fprintf(stderr,
                "Expected QkExitCode_LoopVariableMismatch for a loop variable the body does not "
                "declare, got exit code %u\n",
                exit_code);
        result = EqualityError;
        goto cleanup;
    }

    body = qk_circuit_new(2, 0);
    if (!inner_test_add_input_var(body, var)) {
        fprintf(stderr, "Failed to add the loop variable to the body\n");
        result = RuntimeError;
        qk_circuit_free(body);
        body = NULL;
        goto cleanup;
    }

    range = (QkLoopRange){.start = 0, .stop = 5, .step = 1};
    exit_code = qk_circuit_for_loop_range(circuit, body, qubits, NULL, range,
                                          QkLoopParamKind_NoLoopParam, NULL);
    if (exit_code != QkExitCode_LoopVariableMismatch) {
        fprintf(stderr,
                "Expected QkExitCode_LoopVariableMismatch for a body with an input variable "
                "but no loop variable, got exit code %u\n",
                exit_code);
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_instructions(circuit) != 0) {
        fprintf(stderr, "Expected no instruction to be appended, got %zu\n",
                qk_circuit_num_instructions(circuit));
        result = EqualityError;
    }

cleanup:
    qk_var_free(var);
    qk_circuit_free(circuit);
    return result;
}

// Test while loop with condition on classical register:
// qc.while_loop((cr, (1 << 80) - 1), body, [0, 1], [0, 1])
static int test_while_on_register_large_condition(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkCircuit *circuit = qk_circuit_new(2, 0);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkClassicalRegister *cr = qk_classical_register_new(80, "wide_register");
    qk_circuit_add_classical_register(circuit, cr);

    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};

    uint64_t limbs[2] = {UINT64_MAX, 0xFFFF};
    QkBigUint value = {limbs, 2};
    QkExitCode exit_code =
        qk_circuit_while_loop_reg_biguint(circuit, body, qubits, clbits, cr, &value);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    uint64_t cond_bit_width = qk_control_flow_condition_reg_cond_bit_width(cf_inst);
    if (cond_bit_width <= 64) {
        fprintf(stderr, "Expected condition width to be larger than 64 bits, got %" PRIu64 "\n",
                cond_bit_width);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_classical_register_free(cr);
    qk_circuit_free(circuit);
    return result;
}

// Test if/else with condition on classical bit:
// qc.if_else((qc.clbits[1], False), true_body, false_body, [0, 1], [0, 1])
static int test_if_else_on_bit(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkCircuit *circuit = qk_circuit_new(2, 2);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkCircuit *true_body = build_conditional_body();
    QkCircuit *false_body = build_conditional_body();
    qk_circuit_measure(false_body, 1, 1);

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};
    QkExitCode exit_code =
        qk_circuit_if_else_bit(circuit, true_body, false_body, qubits, clbits, 1, false);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get if else instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_IfElse) {
        fprintf(stderr, "Expected IfElse, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 2) {
        fprintf(stderr, "Expected 2 blocks for IfElse, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_instructions_in_else =
        qk_circuit_num_instructions(qk_control_flow_block_circuit(cf_inst, 1));
    if (num_instructions_in_else != 4) {
        fprintf(stderr, "Expected 4 instructions in else circuit, got %zu\n",
                num_instructions_in_else);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_condition_type(cf_inst);
    if (cond_type != QkConditionType_ClBit) {
        fprintf(stderr, "Expected QkConditionType_ClBit, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionBitInfo bit_info = qk_control_flow_condition_bit_info(cf_inst);
    if (bit_info.clbit != 1) {
        fprintf(stderr, "Expected clbit 1, got %u\n", bit_info.clbit);
        result = EqualityError;
        goto cleanup;
    }

    if (bit_info.condition != false) {
        fprintf(stderr, "Expected condition false, got %d\n", bit_info.condition);
        result = EqualityError;
        goto cleanup;
    }

    // Repeat with a NULL false_body so both cases are tested.
    exit_code =
        qk_circuit_if_else_bit(circuit, build_conditional_body(), NULL, qubits, clbits, 1, false);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    qk_control_flow_instruction_free(cf_inst);
    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 2, NULL);
    num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 1) {
        fprintf(stderr, "Expected 1 block for IfElse without false body, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test if/else with condition on classical register:
// qc.if_else((cr, 7), body, None, [0, 1], [0, 1])
static int test_if_else_on_register(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkBigUint cond_val_biguint = {NULL, 0};
    QkCircuit *circuit = qk_circuit_new(2, 0);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkClassicalRegister *cr = qk_classical_register_new(2, "my_register");
    qk_circuit_add_classical_register(circuit, cr);

    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};

    QkExitCode exit_code = qk_circuit_if_else_reg(circuit, body, NULL, qubits, clbits, cr, 7);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get if else instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_IfElse) {
        fprintf(stderr, "Expected IfElse, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 1) {
        fprintf(stderr, "Expected 1 block for IfElse, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_condition_type(cf_inst);
    if (cond_type != QkConditionType_ClReg) {
        fprintf(stderr, "Expected QkConditionType_ClReg, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    const QkClassicalRegister *reg = qk_control_flow_condition_reg(cf_inst);
    if (reg == NULL) {
        fprintf(stderr, "Expected non-null classical register\n");
        result = NullptrError;
        goto cleanup;
    }

    uint64_t cond_val = qk_control_flow_condition_reg_cond_uint(cf_inst);
    if (cond_val != 7) {
        fprintf(stderr, "Expected condition value 7, got %" PRIu64 "\n", cond_val);
        result = EqualityError;
        goto cleanup;
    }

    cond_val_biguint = qk_control_flow_condition_reg_cond_biguint(cf_inst);
    if (!(cond_val_biguint.num_limbs == 1 && cond_val_biguint.limbs[0] == 7)) {
        fprintf(stderr, "Expected condition value 7, got %" PRIu64 "\n", cond_val);
        result = EqualityError;
        goto cleanup;
    }

    // Repeat with a non-NULL false_body so both cases are tested.
    exit_code = qk_circuit_if_else_reg(circuit, build_conditional_body(), build_conditional_body(),
                                       qubits, clbits, cr, 7);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    qk_control_flow_instruction_free(cf_inst);
    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 2, NULL);
    num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 2) {
        fprintf(stderr, "Expected 2 blocks for IfElse with false body, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }

    qk_biguint_clear(&cond_val_biguint);
    qk_classical_register_free(cr);
    qk_circuit_free(circuit);
    return result;
}

// Test if/else with condition on expression:
// qc.if_else(expr.lift(True), body, None, [0, 1], [0, 1])
static int test_if_else_on_expr(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;

    QkCircuit *circuit = qk_circuit_new(2, 2);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkCircuit *body = build_conditional_body();

    QkDurationInfo unused = {0};
    QkExprNode *expr = inner_test_value(QkExprType_Bool, true, unused, 0, 0);
    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};
    QkExitCode exit_code = qk_circuit_if_else_expr(circuit, body, NULL, qubits, clbits, expr);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get if else instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    QkControlFlowKind kind = qk_control_flow_kind(cf_inst);
    if (kind != QkControlFlowKind_IfElse) {
        fprintf(stderr, "Expected IfElse, got %u\n", kind);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 1) {
        fprintf(stderr, "Expected 1 block for IfElse, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

    QkConditionType cond_type = qk_control_flow_condition_type(cf_inst);
    if (cond_type != QkConditionType_Expr) {
        fprintf(stderr, "Expected QkConditionType_Expr, got %d\n", cond_type);
        result = EqualityError;
        goto cleanup;
    }

    const QkExprNode *ret_expr = qk_control_flow_condition_expr(cf_inst);
    if (ret_expr == NULL) {
        fprintf(stderr, "Expected non-null expression\n");
        result = NullptrError;
        goto cleanup;
    }

    bool expr_val = qk_value_bool(qk_expr_as_value(ret_expr));
    if (!expr_val) {
        fprintf(stderr, "Expected expression true, got %d\n", expr_val);
        result = EqualityError;
        goto cleanup;
    }

    // Repeat with a non-NULL false_body so both cases are tested.
    expr = inner_test_value(QkExprType_Bool, true, unused, 0, 0);
    exit_code = qk_circuit_if_else_expr(circuit, build_conditional_body(), build_conditional_body(),
                                        qubits, clbits, expr);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    qk_control_flow_instruction_free(cf_inst);
    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 2, NULL);
    num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 2) {
        fprintf(stderr, "Expected 2 blocks for IfElse with false body, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

// Test if/else with condition on classical register:
// qc.if_else((cr, (1 << 80) - 1), body, None, [0, 1], [0, 1])
static int test_if_else_on_register_large_condition(void) {
    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkCircuit *circuit = qk_circuit_new(2, 0);
    uint32_t circuit_h_qubits[1] = {1};
    qk_circuit_gate(circuit, QkGate_H, circuit_h_qubits, NULL);

    QkClassicalRegister *cr = qk_classical_register_new(80, "wide_register");
    qk_circuit_add_classical_register(circuit, cr);

    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};

    uint64_t limbs[2] = {UINT64_MAX, 0xFFFF};
    QkBigUint value = {limbs, 2};
    QkExitCode exit_code =
        qk_circuit_if_else_reg_biguint(circuit, body, NULL, qubits, clbits, cr, &value);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 1, NULL);
    uint64_t cond_bit_width = qk_control_flow_condition_reg_cond_bit_width(cf_inst);
    if (cond_bit_width <= 64) {
        fprintf(stderr, "Expected condition width to be larger than 64 bits, got %" PRIu64 "\n",
                cond_bit_width);
        result = EqualityError;
        goto cleanup;
    }

    // Repeat with a non-NULL false_body so both cases are tested.
    exit_code = qk_circuit_if_else_reg_biguint(
        circuit, build_conditional_body(), build_conditional_body(), qubits, clbits, cr, &value);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    qk_control_flow_instruction_free(cf_inst);
    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 2, NULL);
    size_t num_blocks = qk_control_flow_num_blocks(cf_inst);
    if (num_blocks != 2) {
        fprintf(stderr, "Expected 2 blocks for IfElse with false body, got %zu\n", num_blocks);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_classical_register_free(cr);
    qk_circuit_free(circuit);
    return result;
}

// Test the error codes returned when appending an if/else fails.
static int test_if_else_errors(void) {
    int result = Ok;
    QkClassicalRegister *cr = NULL;
    QkExprNode *expr = NULL;
    QkCircuit *circuit = qk_circuit_new(2, 2);
    QkCircuit *body = build_conditional_body();

    uint32_t qubits[2] = {0, 1};
    uint32_t clbits[2] = {0, 1};

    QkExitCode exit_code = qk_circuit_if_else_bit(circuit, body, NULL, qubits, clbits, 2, true);
    if (exit_code != QkExitCode_IndexError) {
        fprintf(stderr, "Expected QkExitCode_IndexError, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    size_t num_instructions = qk_circuit_num_instructions(circuit);
    if (num_instructions != 0) {
        fprintf(stderr,
                "Expected no instructions after a failed qk_circuit_if_else_bit append, got %zu\n",
                num_instructions);
        result = EqualityError;
        goto cleanup;
    }

    cr = qk_classical_register_new(2, "my_register");
    body = build_conditional_body();

    exit_code = qk_circuit_if_else_reg(circuit, body, NULL, qubits, clbits, cr, 3);
    if (exit_code != QkExitCode_RegisterNotFound) {
        fprintf(stderr, "Expected QkExitCode_RegisterNotFound, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    body = build_conditional_body();
    uint64_t limbs[1] = {3};
    QkBigUint value = {limbs, 1};
    exit_code = qk_circuit_if_else_reg_biguint(circuit, body, NULL, qubits, clbits, cr, &value);
    if (exit_code != QkExitCode_RegisterNotFound) {
        fprintf(stderr, "Expected QkExitCode_RegisterNotFound, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    num_instructions = qk_circuit_num_instructions(circuit);
    if (num_instructions != 0) {
        fprintf(stderr,
                "Expected no instructions after a failed qk_circuit_if_else_reg and "
                "qk_circuit_if_else_reg_biguint appends, got %zu\n",
                num_instructions);
        result = EqualityError;
        goto cleanup;
    }

    body = build_conditional_body();
    QkDurationInfo unused = {0};
    expr = inner_test_value(QkExprType_Uint, false, unused, 0, 5);
    exit_code = qk_circuit_if_else_expr(circuit, body, NULL, qubits, clbits, expr);
    if (exit_code != QkExitCode_IncompatibleTypes) {
        fprintf(stderr, "Expected QkExitCode_IncompatibleTypes, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    QkCircuit *true_body = build_conditional_body();
    QkCircuit *false_body = qk_circuit_new(7, 5);
    exit_code = qk_circuit_if_else_bit(circuit, true_body, false_body, qubits, clbits, 1, true);
    if (exit_code != QkExitCode_MismatchedQubits) {
        fprintf(stderr, "Expected QkExitCode_MismatchedQubits, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    num_instructions = qk_circuit_num_instructions(circuit);
    if (num_instructions != 0) {
        fprintf(stderr,
                "Expected no instructions after a failed qk_circuit_if_else_expr append, got %zu\n",
                num_instructions);
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_circuit_free(circuit);
    qk_classical_register_free(cr);
    return result;
}

// Test label retrieval with combination of labels sizes
// with qc.switch(cr[0]) as case:
//     with case((1 << 80) - 1): # a biguint label only
//         qc.x(0)
//     with case(1, 2, 3): # regular labels only
//         qc.h(1)
//     with case((1 << 64) - 1, (1 << 84) - 1, case.DEFAULT): # mixed sized labels
//         qc.y(2)
static int test_switch_case_labels(void) {
    QkCircuit *circuit = qk_circuit_new(3, 1);

    QkSwitchCaseEntry case_entries[3] = {0};

    // Case 0: (1 << 80) - 1 -> a big label only
    QkBigUint big_80 = {(uint64_t[]){UINT64_MAX, (1ULL << 16) - 1}, 2};
    QkCircuit *body0 = qk_circuit_new(3, 1);
    qk_circuit_gate(body0, QkGate_X, (uint32_t[]){0}, NULL);
    case_entries[0].big_labels.labels = &big_80;
    case_entries[0].big_labels.num_labels = 1;
    case_entries[0].body = body0;

    // Case 1: 1, 2, 3 -> regular labels only
    QkCircuit *body1 = qk_circuit_new(3, 1);
    qk_circuit_gate(body1, QkGate_H, (uint32_t[]){1}, NULL);
    case_entries[1].labels.labels = (uint64_t[]){1, 2, 3};
    case_entries[1].labels.num_labels = 3;
    case_entries[1].body = body1;

    // Case 2: (1 << 64) - 1, (1 << 84) - 1, DEFAULT -> mixed labels
    QkBigUint big_84 = {(uint64_t[]){UINT64_MAX, (1ULL << 20) - 1}, 2};
    QkCircuit *body2 = qk_circuit_new(3, 1);
    qk_circuit_gate(body2, QkGate_Y, (uint32_t[]){2}, NULL);
    case_entries[2].labels.labels = (uint64_t[]){UINT64_MAX};
    case_entries[2].labels.num_labels = 1;
    case_entries[2].big_labels.labels = &big_84;
    case_entries[2].big_labels.num_labels = 1;
    case_entries[2].is_default = true;
    case_entries[2].body = body2;

    int result = Ok;
    QkControlFlowInstruction *cf_inst = NULL;
    QkSwitchCaseLabels labels = {NULL, 0};
    QkSwitchCaseBigLabels big_labels = {NULL, 0};

    // The switch takes ownership of the bodies.
    QkExitCode exit_code =
        qk_circuit_switch_bit(circuit, case_entries, 3, (uint32_t[]){0, 1, 2}, (uint32_t[]){0}, 0);
    if (exit_code != QkExitCode_Success) {
        fprintf(stderr, "Expected QkExitCode_Success, got exit code %d\n", exit_code);
        result = EqualityError;
        goto cleanup;
    }

    cf_inst = qk_circuit_get_control_flow_instruction(circuit, 0, NULL);
    if (cf_inst == NULL) {
        fprintf(stderr, "Failed to get switch instruction\n");
        result = NullptrError;
        goto cleanup;
    }

    // Case 0: no regular labels, one big label
    qk_control_flow_switch_case_labels(cf_inst, 0, &labels, &big_labels);
    if (labels.num_labels != 0 || labels.labels != NULL) {
        fprintf(stderr, "Expected no regular labels for case 0, got %zu\n", labels.num_labels);
        result = EqualityError;
        goto cleanup;
    }

    if (big_labels.num_labels != 1 || !biguint_eq(big_labels.labels[0], big_80)) {
        fprintf(stderr, "Expected the single big label (1 << 80) - 1 for case 0\n");
        result = EqualityError;
        goto cleanup;
    }

    qk_control_flow_switch_case_labels_clear(&labels);
    qk_control_flow_switch_case_big_labels_clear(&big_labels);

    // Case 1: regular labels 1, 2, 3, no big labels
    qk_control_flow_switch_case_labels(cf_inst, 1, &labels, &big_labels);
    if (labels.num_labels != 3) {
        fprintf(stderr, "Expected 3 regular labels for case 1, got %zu\n", labels.num_labels);
        result = EqualityError;
        goto cleanup;
    }

    for (size_t i = 0; i < 3; i++) {
        if (labels.labels[i] != i + 1) {
            fprintf(stderr, "Expected label %zu for case 1, got %" PRIu64 "\n", i + 1,
                    labels.labels[i]);
            result = EqualityError;
            goto cleanup;
        }
    }

    if (big_labels.num_labels != 0 || big_labels.labels != NULL) {
        fprintf(stderr, "Expected no big labels for case 1, got %zu\n", big_labels.num_labels);
        result = EqualityError;
        goto cleanup;
    }

    qk_control_flow_switch_case_labels_clear(&labels);
    qk_control_flow_switch_case_big_labels_clear(&big_labels);

    // Case 2: (1 << 64) - 1 fits in 64 bits, (1 << 84) - 1 is big, plus DEFAULT
    qk_control_flow_switch_case_labels(cf_inst, 2, &labels, &big_labels);
    if (labels.num_labels != 1 || labels.labels[0] != UINT64_MAX) {
        fprintf(stderr, "Expected the single regular label (1 << 64) - 1 for case 2\n");
        result = EqualityError;
        goto cleanup;
    }

    if (big_labels.num_labels != 1 || !biguint_eq(big_labels.labels[0], big_84)) {
        fprintf(stderr, "Expected the single big label (1 << 84) - 1 for case 2\n");
        result = EqualityError;
        goto cleanup;
    }

    if (!qk_control_flow_switch_is_case_default(cf_inst, 2)) {
        fprintf(stderr, "Expected case 2 to be default, but it is not\n");
        result = EqualityError;
        goto cleanup;
    }

cleanup:
    qk_control_flow_switch_case_labels_clear(&labels);
    qk_control_flow_switch_case_big_labels_clear(&big_labels);
    if (cf_inst != NULL) {
        qk_control_flow_instruction_free(cf_inst);
    }
    qk_circuit_free(circuit);
    return result;
}

int test_control_flow(void) {
    int num_failed = 0;

    num_failed += RUN_TEST(test_box_and_bit_mapping);
    num_failed += RUN_TEST(test_box_without_duration);
    num_failed += RUN_TEST(test_box_with_duration_expr);
    num_failed += RUN_TEST(test_box_duration_dt);
    num_failed += RUN_TEST(test_box_index);
    num_failed += RUN_TEST(test_box_errors);
    num_failed += RUN_TEST(test_for_nested_break_continue);
    num_failed += RUN_TEST(test_switch_case_on_register);
    num_failed += RUN_TEST(test_while_on_bit);
    num_failed += RUN_TEST(test_while_on_register);
    num_failed += RUN_TEST(test_while_on_expr);
    num_failed += RUN_TEST(test_switch_case_on_bit);
    num_failed += RUN_TEST(test_switch_case_on_expr);
    num_failed += RUN_TEST(test_for_loop_over_range);
    num_failed += RUN_TEST(test_while_on_register_large_condition);
    num_failed += RUN_TEST(test_while_loop_errors);
    num_failed += RUN_TEST(test_build_for_loop_over_range);
    num_failed += RUN_TEST(test_build_for_loop_over_elements);
    num_failed += RUN_TEST(test_build_for_loop_invalid_input);
    num_failed += RUN_TEST(test_build_for_loop_invalid_loop_variable);
    num_failed += RUN_TEST(test_build_for_loop_without_loop_param);
    num_failed += RUN_TEST(test_if_else_on_bit);
    num_failed += RUN_TEST(test_if_else_on_register);
    num_failed += RUN_TEST(test_if_else_on_expr);
    num_failed += RUN_TEST(test_if_else_on_register_large_condition);
    num_failed += RUN_TEST(test_if_else_errors);
    num_failed += RUN_TEST(test_switch_case_labels);

    fflush(stderr);
    fprintf(stderr, "=== Number of failed subtests: %i\n", num_failed);

    return num_failed;
}
