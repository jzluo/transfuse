/* The `main` of a program: starts Python, and then runs the Blood `main`.

   program.py compiles this with settings.h, which says where Python is, and links it with the
   library that Blood compiled and with libpython. The program holds the GIL from beginning to end,
   except inside python.release, and all of its Python objects belong to one tf_call. */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "blood.h"
#include "settings.h"

#define TF_PROGRAM
#define TF_ID(pointer) ((uint64_t)(uintptr_t)(pointer))

/* The exit status after a trap, the same as in other Blood programs. */
#define TF_TRAPPED 101

/* Where the Blood runtime looks for the arguments. */
extern int __blood_argc;
extern char **__blood_argv;

const char *tf_cpu_lacks(void);

/* Definitions that objects.h needs. */

typedef struct tf_call {
    PyThreadState *released; /* set while the GIL is released */
    size_t kept_count, kept_room;
    PyObject **kept;
    uint32_t serial;
    uint32_t *stamps; /* the serial of each of `kept`, once python.tidy has released some */
    size_t stamp_room;
    struct tf_call *outer;
} tf_call;

static _Thread_local tf_call *tf_running; /* on the main thread this is the program */

/* Keeps a new reference. Returns the object, or 0 if it is NULL. */
static uint64_t tf_keep(tf_call *call, PyObject *object)
{
    if (object == NULL) {
        return 0;
    }
    if (call->kept_count == call->kept_room) {
        size_t room = call->kept_room ? call->kept_room * 2 : 64;
        PyObject **kept = PyMem_Realloc(call->kept, room * sizeof(PyObject *));
        if (kept == NULL) {
            Py_DECREF(object);
            PyErr_NoMemory();
            return 0;
        }
        call->kept = kept;
        call->kept_room = room;
    }
    call->kept[call->kept_count++] = object;
    return TF_ID(object);
}

static void tf_lock(uint64_t tf)
{
    tf_call *call = (tf_call *)(uintptr_t)tf;
    PyEval_RestoreThread(call->released);
    call->released = NULL;
}

/* Takes the exception that is set, as one object with its traceback. */
static PyObject *tf_fetch(void)
{
    PyObject *type, *value, *traceback;
    PyErr_Fetch(&type, &value, &traceback);
    PyErr_NormalizeException(&type, &value, &traceback);
    if (traceback != NULL && value != NULL) {
        PyException_SetTraceback(value, traceback);
    }
    Py_XDECREF(type);
    Py_XDECREF(traceback);
    return value;
}

#include "objects.h"

/* Every object that Blood received as a `python.Kept`, by its address. They stay until the program
   ends. */
static PyObject *tf_held;

uint64_t tfpy_keep(uint64_t o)
{
    PyObject *object = tfpy_object(o), *address = object ? PyLong_FromVoidPtr(object) : NULL;
    int ok = address != NULL && PyDict_SetItem(tf_held, address, object) == 0;
    Py_XDECREF(address);
    return ok ? TF_ID(object) : 0;
}

uint64_t tfpy_kept(uint64_t id)
{
    PyObject *address = tfpy_current() ? PyLong_FromUnsignedLongLong(id) : NULL;
    PyObject *object = address ? Py_XNewRef(PyDict_GetItemWithError(tf_held, address)) : NULL;
    if (address != NULL && object == NULL && !PyErr_Occurred()) {
        PyErr_SetString(PyExc_RuntimeError, "this python.Kept doesn't hold an object");
    }
    Py_XDECREF(address);
    return tfpy_id(object);
}

/* Ending the program. */

/* Releases every object, so that files are flushed and closed. */
static void tf_release_all(void)
{
    tfpy_sweep(0);
    Py_CLEAR(tf_held);
}

/* Ends the program with SIGPIPE if the reader of its output is gone, as in `| head`. */
static void tf_check_pipe(void)
{
    struct pollfd output = {.fd = STDOUT_FILENO, .events = POLLOUT};
    if (poll(&output, 1, 0) > 0 && output.revents & (POLLERR | POLLHUP)) {
        signal(SIGPIPE, SIG_DFL);
        raise(SIGPIPE);
    }
}

/* Blood's `main` failed with a python.Error. Returns the exit status, unless the exception is a
   SystemExit, which ends the program here. */
uint8_t tf_uncaught(uint64_t id)
{
    PyObject *raised = Py_XNewRef(tfpy_object(id));
    if (raised != NULL) {
        tf_release_all();
        PyErr_SetObject((PyObject *)Py_TYPE(raised), raised);
        Py_DECREF(raised);
    }
    if (PyErr_ExceptionMatches(PyExc_BrokenPipeError)) {
        tf_check_pipe();
    }
    PyErr_Print();
    return 1;
}

/* Blood's `main` failed with a Blood error. Returns the exit status. */
uint8_t tf_failed(const uint8_t *text, size_t length, bool broken_pipe)
{
    if (broken_pipe) {
        tf_check_pipe();
    }
    fprintf(stderr, "blood failure: %.*s\n", (int)length, (const char *)text);
    return 1;
}

/* Prints a trap as other Blood programs do, but with the user's names and paths. The message is
   like "trap: bounds_check in app:app.main#1f8a... at app/app.blood:12: index 3 out of bounds for
   len 2". */
static void tf_print_trap(void)
{
    static const char *const names[][2] = {TF_NAMES};
    const char *message = blood_last_trap_msg();
    message += strncmp(message, "trap: ", 6) == 0 ? 6 : 0;
    fputs("blood trap: ", stderr);
    for (char before = ' '; *message != 0;) {
        size_t hash = *message == '#' ? strspn(message + 1, "0123456789abcdef") : 0;
        size_t length = hash >= 32 ? hash + 1 : 0;
        for (size_t i = 0; (before == ' ' || before == ':') && i < sizeof(names) / sizeof(*names);
             i++) {
            if (length == 0 && strncmp(message, names[i][0], strlen(names[i][0])) == 0) {
                fputs(names[i][1], stderr);
                length = strlen(names[i][0]);
            }
        }
        if (length == 0) {
            fputc(*message, stderr);
            length = 1;
        }
        message += length;
        before = message[-1];
    }
    fputc('\n', stderr);
}

/* Starting the program. */

/* Whether an interpreter exists and its packages are for this version of Python. */
static bool tf_suits(const char *python)
{
    struct stat found;
    char path[PATH_MAX];
    if (stat(python, &found) != 0) {
        return false;
    }
    size_t length = strlen(python);
    for (int ups = 0; ups < 2 && length > 0; ups += python[length] == '/') {
        length--;
    }
    snprintf(path, sizeof(path), "%.*s/pyvenv.cfg", (int)length, python);
    if (stat(path, &found) != 0) {
        return true; /* it isn't in a virtual environment */
    }
    snprintf(path, sizeof(path), "%.*s/lib/" TF_LIBRARY, (int)length, python);
    return stat(path, &found) == 0;
}

/* The interpreter whose environment to use: the one that the program was built with, or else the
   active virtual environment's, or else the base interpreter. NULL if none of them exists, and then
   Python chooses. */
static const char *tf_find_python(void)
{
    static char active[PATH_MAX];
    const char *environment = getenv("VIRTUAL_ENV");
    if (tf_suits(TF_PYTHON)) {
        return TF_PYTHON;
    }
    if (environment != NULL && *environment != 0) {
        snprintf(active, sizeof(active), "%s/bin/python", environment);
        if (tf_suits(active)) {
            return active;
        }
    }
    return tf_suits(TF_BASE_PYTHON) ? TF_BASE_PYTHON : NULL;
}

/* Starts Python like `python -u`, except that Ctrl-C ends the program. Its output isn't buffered,
   so that it stays in order with Blood's. */
static void tf_start_python(int argc, char **argv)
{
    const char *python = tf_find_python();
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;
    config.buffered_stdio = 0;
    config.install_signal_handlers = 0;
    signal(SIGPIPE, SIG_IGN); /* Python's libraries expect an error instead */
    PyStatus status = PyConfig_SetBytesArgv(&config, argc, argv);
    if (!PyStatus_Exception(status) && python != NULL) {
        status = PyConfig_SetBytesString(&config, &config.program_name, python);
    }
    if (!PyStatus_Exception(status)) {
        status = PyConfig_Read(&config);
    }
    if (!PyStatus_Exception(status)) {
        status = Py_InitializeFromConfig(&config);
    }
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }
#ifdef TF_FOLDER
    PyObject *path = PySys_GetObject("path"), *folder = PyUnicode_DecodeFSDefault(TF_FOLDER);
    if (!config.safe_path && (folder == NULL || PyList_Insert(path, 0, folder) < 0)) {
        PyErr_Print();
    }
    Py_XDECREF(folder);
#endif
    PyConfig_Clear(&config);
    /* The first import of `signal`, which many modules do, makes Ctrl-C a KeyboardInterrupt. */
    PyObject *names = PyDict_New();
    PyObject *done = names ? PyRun_String("import _signal as s\n"
                                          "if s.getsignal(s.SIGINT) is s.default_int_handler:\n"
                                          "    s.signal(s.SIGINT, s.SIG_DFL)\n",
                                          Py_file_input, names, names)
                           : NULL;
    if (done == NULL) {
        PyErr_Print();
    }
    Py_XDECREF(done);
    Py_XDECREF(names);
}

int main(int argc, char **argv)
{
    const char *lacks = tf_cpu_lacks();
    if (lacks != NULL) {
        fprintf(stderr, "%s: %s\n", argv[0], lacks);
        return 1;
    }
    __blood_argc = argc;
    __blood_argv = argv;
    tf_start_python(argc, argv);
    tf_call call = {0};
    tf_held = PyDict_New();
    tf_begin_python(&call);
    int status = tf_program();
    if (blood_cdylib_last_trap() != 0) {
        tf_print_trap();
        fflush(NULL);
        _exit(TF_TRAPPED);
    }
    tf_release_all();
    Py_Finalize();
    return status;
}
