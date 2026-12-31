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

#include <qiskit.h>
#include <stdio.h>
#include <string.h>

const char *unsupported_names[] = {
    "acquire_inst_with_kernel_and_disc.qpy",
    "referenced_schedule_blocks.qpy",
    "schedule_blocks.qpy",
};
const char *python_required_names[] = {
    "annotated.qpy", "clifford.qpy",    "controlled_gates.qpy", "open_controlled_gates.qpy",
    "pauli_evo.qpy", "pulse_gates.qpy", "qft_circuit.qpy",      "string_parameters.qpy",
};

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Invalid argument count %d expected 2 versions version and path\n", argc - 1);
        return -1;
    }
    int major, minor, patch;
    if (sscanf(argv[1], "%d.%d.%d", &major, &minor, &patch) != 3) {
        printf("Invalid version format, expected Major.Minor.Patch got %s\n", argv[1]);
        exit(2);
    }
    bool should_error_version_too_old = false;
    if (major < 1 || (major == 1 && minor < 3)) {
        should_error_version_too_old = true;
    }
    bool unsupported_circuit = false;
    for (int i = 0; i < 3; i++) {
        if (strstr(argv[2], unsupported_names[i]) != NULL) {
            unsupported_circuit = true;
            break;
        }
    }
    bool python_required = false;
    if (!unsupported_circuit) {
        for (int i = 0; i < 8; i++) {
            if (strstr(argv[2], python_required_names[i]) != NULL) {
                python_required = true;
                break;
            }
        }
    }
    QkQpyLoadedCircuits loaded = {NULL, 0};
    char *error = "";
    QkExitCode result = qk_qpy_load_file(&loaded, argv[2], &error);
    if (should_error_version_too_old && result == QkExitCode_QpyError) {
        if (strstr(error, "is not supported in QPY version") == NULL ||
            strstr(error, "Minimum required version is") == NULL) {
            printf("Expected a QPY Error for unsupported QPY version instead got:\n%s\n", error);
            return 4;
        }
        return 0;
    } else if (should_error_version_too_old && result == QkExitCode_Success) {
        printf("Qpy loading of an unsupported QPY version succeeded unexpectedly\n");
        return 3;
    }
    if (python_required && result == QkExitCode_QpyError) {
        if (strstr(error, "is only available when QPY is invoked from Python") == NULL) {
            printf("Expected a QPY Error for Python being required instead got:\n%s\n", error);
            return 5;
        }
        return 0;
    } else if (python_required && result == QkExitCode_Success) {
        printf("Qpy loading of a file requiring Python succeeded unexpectedly\n");
        return 6;
    }
    if (unsupported_circuit && result == QkExitCode_QpyError) {
        if (strstr(error, "cannot be loaded") == NULL) {
            printf("Expected a QPY Error for unsupported type instead got:\n%s\n", error);
            return 7;
        }
        return 0;
    } else if (unsupported_circuit && result == QkExitCode_Success) {
        printf("Qpy loading of a unsupported type succeeded unexpectedly\n");
        return 8;
    }
    if (result != QkExitCode_Success) {
        printf("QPY loading errored:\n%s", error);
        return 1;
    }
    return 0;
}
