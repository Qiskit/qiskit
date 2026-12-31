// This code is part of Qiskit.
//
// (C) Copyright IBM 2025
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

#include "common.h"

#include <qiskit.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

static QkObs *make_1q_pauli(uint32_t num_qubits, uint32_t q, QkBitTerm bt, QkComplex64 coeff) {
    QkObs *obs = qk_obs_zero(num_qubits);
    if (obs == NULL) {
        return NULL;
    }

    // IMPORTANT: these must NOT be const, because QkObsTerm stores non-const pointers.
    uint32_t idx[1] = {q};
    QkBitTerm bits[1] = {bt};

    QkObsTerm term = (QkObsTerm){
        .coeff = coeff,
        .len = 1,
        .bit_terms = bits,
        .indices = idx,
        .num_qubits = num_qubits,
    };

    if (qk_obs_add_term(obs, &term) != 0) {
        qk_obs_free(obs);
        return NULL;
    }
    return obs;
}

static QkObs *make_2q_pauli(uint32_t num_qubits, uint32_t q0, QkBitTerm bt0, uint32_t q1,
                            QkBitTerm bt1, QkComplex64 coeff) {
    QkObs *obs = qk_obs_zero(num_qubits);
    if (obs == NULL) {
        return NULL;
    }

    // IMPORTANT: these must NOT be const, because QkObsTerm stores non-const pointers.
    uint32_t idx[2] = {q0, q1};
    QkBitTerm bits[2] = {bt0, bt1};

    QkObsTerm term = (QkObsTerm){
        .coeff = coeff,
        .len = 2,
        .bit_terms = bits,
        .indices = idx,
        .num_qubits = num_qubits,
    };

    if (qk_obs_add_term(obs, &term) != 0) {
        qk_obs_free(obs);
        return NULL;
    }
    return obs;
}

/**
 * Verify the name, qubit operands and parameter count of an instruction.
 */
static bool check_instruction(const QkCircuit *circ, size_t index, const char *expected_name,
                              uint32_t expected_num_qubits, const uint32_t *expected_qubits,
                              uint32_t expected_num_params) {
    if (index >= qk_circuit_num_instructions(circ)) {
        fprintf(stderr, "Instruction index %zu is out of bounds\n", index);
        return false;
    }

    QkCircuitInstruction inst;
    qk_circuit_get_instruction(circ, index, &inst);

    bool matches = true;

    if (strcmp(inst.name, expected_name) != 0) {
        fprintf(stderr, "Instruction %zu: expected %s, found %s\n", index, expected_name,
                inst.name);
        matches = false;
    }

    if (inst.num_qubits != expected_num_qubits) {
        fprintf(stderr, "Instruction %zu: unexpected number of qubits\n", index);
        matches = false;
    } else {
        for (uint32_t i = 0; i < expected_num_qubits; i++) {
            if (inst.qubits[i] != expected_qubits[i]) {
                fprintf(stderr, "Instruction %zu: unexpected qubit at position %u\n", index, i);
                matches = false;
                break;
            }
        }
    }

    if (inst.num_params != expected_num_params) {
        fprintf(stderr, "Instruction %zu: unexpected number of parameters\n", index);
        matches = false;
    }

    if (inst.num_clbits != 0) {
        fprintf(stderr, "Instruction %zu: unexpected classical bits\n", index);
        matches = false;
    }

    qk_circuit_instruction_clear(&inst);
    return matches;
}

// -----------------------------------------------------------------------------
// Tests: qk_circuit_library_qaoa_ansatz (parameterized)
// -----------------------------------------------------------------------------

static int test_qaoa_ansatz_null_cost_returns_null(void) {
    int result = Ok;

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(
        /*cost=*/NULL,
        /*reps=*/1,
        /*insert_barriers=*/false,
        /*mixer=*/NULL);

    if (circ != NULL) {
        fprintf(stderr, "Expected NULL circuit for NULL cost, got non-NULL\n");
        qk_circuit_free(circ);
        result = EqualityError;
    }

    return result;
}

static int test_qaoa_ansatz_reps_zero_returns_null(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.0, .im = 0.0});
    if (cost == NULL) {
        fprintf(stderr, "Failed to build cost observable\n");
        return EqualityError;
    }

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, 0, false, NULL);
    if (circ != NULL) {
        fprintf(stderr, "Expected NULL circuit for reps=0, got non-NULL\n");
        qk_circuit_free(circ);
        result = EqualityError;
    }

    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_simple_cost_returns_circuit(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.5, .im = 0.0});

    if (cost == NULL) {
        return RuntimeError;
    }

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, NULL);

    if (circ == NULL) {
        fprintf(stderr, "Expected a non-NULL QAOA circuit\n");
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_qubits(circ) != 1 || qk_circuit_num_instructions(circ) != 3 ||
        qk_circuit_num_param_symbols(circ) != 2) {
        fprintf(stderr, "Unexpected QAOA circuit dimensions\n");
        result = EqualityError;
        goto cleanup;
    }

    uint32_t q0[1] = {0};

    if (!check_instruction(circ, 0, "h", 1, q0, 0) || !check_instruction(circ, 1, "rz", 1, q0, 1) ||
        !check_instruction(circ, 2, "rx", 1, q0, 1)) {
        result = EqualityError;
    }

cleanup:
    qk_circuit_free(circ);
    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_cost_with_projector_bitterm_returns_circuit(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Plus, (QkComplex64){.re = 1.0, .im = 0.0});
    if (cost == NULL) {
        fprintf(stderr, "Failed to build cost observable\n");
        return EqualityError;
    }

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, NULL);
    if (circ == NULL) {
        fprintf(stderr, "Expected non-NULL circuit for projector BitTerm, got NULL\n");
        result = EqualityError;
    }

    if (circ != NULL) {
        qk_circuit_free(circ);
    }
    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_cost_with_imag_coeff_returns_null(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.0, .im = 0.25});
    if (cost == NULL) {
        fprintf(stderr, "Failed to build cost observable\n");
        return EqualityError;
    }

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, NULL);
    if (circ != NULL) {
        fprintf(stderr, "Expected NULL circuit for imaginary coefficient, got non-NULL\n");
        qk_circuit_free(circ);
        result = EqualityError;
    }

    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_mixer_num_qubits_mismatch_returns_null(void) {
    int result = Ok;

    QkObs *cost =
        make_2q_pauli(2, 0, QkBitTerm_Z, 1, QkBitTerm_Z, (QkComplex64){.re = 1.0, .im = 0.0});
    if (cost == NULL) {
        fprintf(stderr, "Failed to build cost observable\n");
        return EqualityError;
    }

    // Mixer: 1 qubit (X0) -> mismatch
    QkObs *mixer = make_1q_pauli(1, 0, QkBitTerm_X, (QkComplex64){.re = 1.0, .im = 0.0});
    if (mixer == NULL) {
        fprintf(stderr, "Failed to build mixer observable\n");
        qk_obs_free(cost);
        return EqualityError;
    }

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, mixer);
    if (circ != NULL) {
        fprintf(stderr, "Expected NULL circuit for mixer num_qubits mismatch, got non-NULL\n");
        qk_circuit_free(circ);
        result = EqualityError;
    }

    qk_obs_free(cost);
    qk_obs_free(mixer);
    return result;
}

static int test_qaoa_ansatz_insert_barriers_true_returns_circuit(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.0, .im = 0.0});

    if (cost == NULL) {
        return RuntimeError;
    }

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, 2, true, NULL);

    if (circ == NULL) {
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_qubits(circ) != 1 || qk_circuit_num_instructions(circ) != 8 ||
        qk_circuit_num_param_symbols(circ) != 4) {
        fprintf(stderr, "Unexpected circuit dimensions for two repetitions\n");
        result = EqualityError;
        goto cleanup;
    }

    const char *expected_names[] = {
        "h", "rz", "barrier", "rx", "barrier", "rz", "barrier", "rx",
    };

    const uint32_t expected_params[] = {
        0, 1, 0, 1, 0, 1, 0, 1,
    };

    uint32_t q0[1] = {0};

    for (size_t i = 0; i < 8; i++) {
        if (!check_instruction(circ, i, expected_names[i], 1, q0, expected_params[i])) {
            result = EqualityError;
            goto cleanup;
        }
    }

cleanup:
    qk_circuit_free(circ);
    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_custom_mixer(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.5, .im = 0.0});

    QkObs *mixer = make_1q_pauli(1, 0, QkBitTerm_Y, (QkComplex64){.re = 0.75, .im = 0.0});

    QkCircuit *circ = NULL;

    if (cost == NULL || mixer == NULL) {
        result = RuntimeError;
        goto cleanup;
    }

    circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, mixer);

    if (circ == NULL) {
        fprintf(stderr, "Failed to construct QAOA with a valid custom mixer\n");
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_qubits(circ) != 1 || qk_circuit_num_instructions(circ) != 3 ||
        qk_circuit_num_param_symbols(circ) != 2) {
        result = EqualityError;
        goto cleanup;
    }

    uint32_t q0[1] = {0};

    if (!check_instruction(circ, 0, "h", 1, q0, 0) || !check_instruction(circ, 1, "rz", 1, q0, 1) ||
        !check_instruction(circ, 2, "ry", 1, q0, 1)) {
        result = EqualityError;
    }

cleanup:
    qk_circuit_free(circ);
    qk_obs_free(mixer);
    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_mixer_with_imag_coeff_returns_null(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.0, .im = 0.0});

    QkObs *mixer = make_1q_pauli(1, 0, QkBitTerm_X, (QkComplex64){.re = 1.0, .im = 0.25});

    QkCircuit *circ = NULL;

    if (cost == NULL || mixer == NULL) {
        result = RuntimeError;
        goto cleanup;
    }

    circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, mixer);

    if (circ != NULL) {
        fprintf(stderr, "Expected NULL for mixer with imaginary coefficient\n");
        result = EqualityError;
    }

cleanup:
    qk_circuit_free(circ);
    qk_obs_free(mixer);
    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_multiple_reps_without_barriers(void) {
    int result = Ok;

    QkObs *cost = make_1q_pauli(1, 0, QkBitTerm_Z, (QkComplex64){.re = 1.0, .im = 0.0});

    if (cost == NULL) {
        return RuntimeError;
    }

    const uint32_t reps = 3;

    QkCircuit *circ = qk_circuit_library_qaoa_ansatz(cost, reps, false, NULL);

    if (circ == NULL) {
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_qubits(circ) != 1 || qk_circuit_num_instructions(circ) != 7 ||
        qk_circuit_num_param_symbols(circ) != 6) {
        fprintf(stderr, "Unexpected circuit dimensions for three repetitions\n");
        result = EqualityError;
        goto cleanup;
    }

    uint32_t q0[1] = {0};

    if (!check_instruction(circ, 0, "h", 1, q0, 0)) {
        result = EqualityError;
        goto cleanup;
    }

    for (uint32_t layer = 0; layer < reps; layer++) {
        size_t index = 1 + 2 * layer;

        if (!check_instruction(circ, index, "rz", 1, q0, 1) ||
            !check_instruction(circ, index + 1, "rx", 1, q0, 1)) {
            result = EqualityError;
            goto cleanup;
        }
    }

cleanup:
    qk_circuit_free(circ);
    qk_obs_free(cost);
    return result;
}

static int test_qaoa_ansatz_identity_cost(void) {
    int result = Ok;

    QkObs *cost = qk_obs_zero(1);
    QkCircuit *circ = NULL;
    QkParam *phase = NULL;

    if (cost == NULL) {
        return RuntimeError;
    }

    QkObsTerm term = {
        .coeff = {.re = 1.5, .im = 0.0},
        .len = 0,
        .bit_terms = NULL,
        .indices = NULL,
        .num_qubits = 1,
    };

    if (qk_obs_add_term(cost, &term) != QkExitCode_Success) {
        result = RuntimeError;
        goto cleanup;
    }

    circ = qk_circuit_library_qaoa_ansatz(cost, 1, false, NULL);

    if (circ == NULL) {
        result = EqualityError;
        goto cleanup;
    }

    if (qk_circuit_num_qubits(circ) != 1 || qk_circuit_num_instructions(circ) != 2 ||
        qk_circuit_num_param_symbols(circ) != 2) {
        fprintf(stderr, "Unexpected circuit dimensions for identity cost\n");
        result = EqualityError;
        goto cleanup;
    }

    uint32_t q0[1] = {0};

    if (!check_instruction(circ, 0, "h", 1, q0, 0) || !check_instruction(circ, 1, "rx", 1, q0, 1)) {
        result = EqualityError;
        goto cleanup;
    }

    phase = qk_circuit_global_phase(circ);

    if (phase == NULL || qk_param_kind(phase) != QkParamKind_ParameterExpression) {
        fprintf(stderr, "Expected a symbolic global phase for identity cost\n");
        result = EqualityError;
    }

cleanup:
    if (phase != NULL) {
        qk_param_free(phase);
    }
    qk_circuit_free(circ);
    qk_obs_free(cost);
    return result;
}

// -----------------------------------------------------------------------------
// Entry point
// -----------------------------------------------------------------------------

int test_qaoa_ansatz(void) {
    int num_failed = 0;

    num_failed += RUN_TEST(test_qaoa_ansatz_null_cost_returns_null);
    num_failed += RUN_TEST(test_qaoa_ansatz_reps_zero_returns_null);
    num_failed += RUN_TEST(test_qaoa_ansatz_simple_cost_returns_circuit);
    num_failed += RUN_TEST(test_qaoa_ansatz_cost_with_projector_bitterm_returns_circuit);
    num_failed += RUN_TEST(test_qaoa_ansatz_cost_with_imag_coeff_returns_null);
    num_failed += RUN_TEST(test_qaoa_ansatz_mixer_num_qubits_mismatch_returns_null);
    num_failed += RUN_TEST(test_qaoa_ansatz_insert_barriers_true_returns_circuit);
    num_failed += RUN_TEST(test_qaoa_ansatz_custom_mixer);
    num_failed += RUN_TEST(test_qaoa_ansatz_mixer_with_imag_coeff_returns_null);
    num_failed += RUN_TEST(test_qaoa_ansatz_multiple_reps_without_barriers);
    num_failed += RUN_TEST(test_qaoa_ansatz_identity_cost);

    fflush(stderr);
    fprintf(stderr, "=== Number of failed subtests (QAOA ansatz): %i\n", num_failed);

    return num_failed;
}