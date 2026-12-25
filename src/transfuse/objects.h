/* Per-call object table for Blood's `python` package. The package calls Python's C API directly
   and uses these helpers for anything tied to the active call. Included by both runtime.c
   (extensions) and program.c (standalone programs).

   Blood refers to an object by an id: a serial number, then an index in the list of objects that
   the call keeps. Each call has a different serial number, and gets a new one when it releases some
   of its objects. An id is invalid if it is from another call, if its object was released, or if
   the GIL isn't held. The operation then fails without using Python. */

static uint32_t tfpy_next_serial(void)
{
    static _Atomic(uint32_t) last;
    uint32_t serial = atomic_fetch_add(&last, 1) + 1;
    return serial != 0 ? serial : atomic_fetch_add(&last, 1) + 1;
}

/* Lets this thread use the objects of `call`. */
static void tf_begin_python(tf_call *call)
{
    call->serial = tfpy_next_serial();
    call->outer = tf_running;
    tf_running = call;
}

static tf_call *tfpy_current(void)
{
    return tf_running != NULL && tf_running->released == NULL ? tf_running : NULL;
}

/* The serial number of the object at an index, or 0. */
static uint32_t tfpy_serial_at(const tf_call *call, size_t at)
{
    if (at == 0 || at > call->kept_count) {
        return 0;
    }
    return call->stamps == NULL ? call->serial : at <= call->stamp_room ? call->stamps[at - 1] : 0;
}

static PyObject *tfpy_object(uint64_t id)
{
    tf_call *call = tfpy_current();
    uint32_t at = (uint32_t)id, serial = (uint32_t)(id >> 32);
    if (call == NULL) {
        return NULL;
    }
    if (serial == 0 || serial != tfpy_serial_at(call, at)) {
        if (!PyErr_Occurred()) {
            /* The id is 0 if the object couldn't be made because the GIL isn't held. */
            PyErr_SetString(PyExc_RuntimeError,
                            id == 0 ? "Python objects were used where the GIL isn't held"
                                    : "a python.Object was used after its call returned, or after "
                                      "the python.tidy it came from");
        }
        return NULL;
    }
    return call->kept[at - 1];
}

/* Makes room for the serial number of each object the call keeps. */
static int tfpy_stamp_room(tf_call *call)
{
    size_t room = call->kept_room;
    uint32_t *stamps = PyMem_Realloc(call->stamps, room * sizeof(uint32_t));
    if (stamps == NULL) {
        return 0;
    }
    if (call->stamps == NULL) {
        for (size_t i = 0; i < call->kept_count; i++) {
            stamps[i] = call->serial;
        }
        call->stamp_room = call->kept_count;
    }
    memset(stamps + call->stamp_room, 0, (room - call->stamp_room) * sizeof(uint32_t));
    call->stamps = stamps;
    call->stamp_room = room;
    return 1;
}

/* An id for a new reference, or 0. */
static uint64_t tfpy_id(PyObject *object)
{
    tf_call *call = tfpy_current();
    if (call == NULL || tf_keep(call, object) == 0) {
        return 0;
    }
    if (call->stamps != NULL) {
        if (call->kept_count > call->stamp_room && !tfpy_stamp_room(call)) {
            PyErr_NoMemory();
            return 0;
        }
        call->stamps[call->kept_count - 1] = call->serial;
    }
    return (uint64_t)call->serial << 32 | (uint32_t)call->kept_count;
}

#ifndef TF_PROGRAM
/* For the bridge. */

/* Activates the per-call Python object table for a call that has started. */
void tf_use_python(uint64_t tf) { tf_begin_python(TF_CALL(tf)); }

uint64_t tf_hold(uint64_t o) { return tfpy_current() ? tfpy_id(Py_NewRef(TF_OBJECT_OF(o))) : 0; }

/* Returns a new reference for `id`, or 0 on error. */
uint64_t tf_held(uint64_t id) { return TF_ID(Py_XNewRef(tfpy_object(id))); }

/* The function failed with a python.Error, whose exception is raised. */
void tf_reraise(uint64_t tf, uint64_t id)
{
    (void)tf;
    PyObject *raised = tfpy_object(id);
    if (raised != NULL && PyExceptionInstance_Check(raised)) {
        PyErr_SetObject((PyObject *)Py_TYPE(raised), raised);
    } else if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Python objects were used where the GIL isn't held");
    }
}

uint64_t tfpy_keep(uint64_t o)
{
    PyObject *object = tfpy_object(o);
    return object ? tf_keep_fresh(tf_running, tf_hold_object(Py_NewRef(object))) : 0;
}

uint64_t tfpy_kept(uint64_t id)
{
    return tfpy_current() ? tfpy_id(TF_OBJECT_OF(tf_kept_object(id))) : 0;
}
#endif

/* For the package. */

bool tfpy_is_ready(void) { return tfpy_current() != NULL; }

/* Returns the borrowed `PyObject*` for `id`, or 0 with an exception set. */
uint64_t tfpy_address(uint64_t id) { return TF_ID(tfpy_object(id)); }

/* Registers a new `PyObject*` reference on the call frame and returns its id, or 0 on error. */
uint64_t tfpy_hold(uint64_t o) { return tfpy_id((PyObject *)(uintptr_t)o); }

/* The index of the next object that the call will keep. */
uint64_t tfpy_mark(void) { return tfpy_current() ? tf_running->kept_count : UINT64_MAX; }

/* Releases the objects kept since tfpy_mark returned `from`. */
void tfpy_sweep(uint64_t from)
{
    tf_call *call = tfpy_current();
    if (call == NULL || from >= call->kept_count) {
        return;
    }
    if (call->stamps == NULL && !tfpy_stamp_room(call)) {
        return; /* they stay until the call ends */
    }
    if (from < call->stamp_room) {
        memset(call->stamps + from, 0, (call->stamp_room - from) * sizeof(uint32_t));
    }
    call->serial = tfpy_next_serial();
    while (call->kept_count > from) {
        PyObject *object = call->kept[--call->kept_count];
        Py_DECREF(object);
    }
}

uint64_t tfpy_caught(void)
{
    return tfpy_current() ? tfpy_id(tf_fetch()) : 0;
}

/* Returns the id of the latest exception kept since `from` (from `tfpy_mark`), or 0. */
uint64_t tfpy_failure(uint64_t from)
{
    tf_call *call = tfpy_current();
    for (size_t i = call ? call->kept_count : 0; i > from; i--) {
        if (PyExceptionInstance_Check(call->kept[i - 1])) {
            return (uint64_t)tfpy_serial_at(call, i) << 32 | (uint32_t)i;
        }
    }
    return 0;
}

/* Indexes match the constants in python.blood. */
uint64_t tfpy_known(uint32_t which)
{
    PyObject *known[] = {Py_None, Py_False, Py_True, PyExc_TypeError, PyExc_ValueError,
                         PyExc_RuntimeError, PyExc_OverflowError};
    return TF_ID(known[which]);
}

uint64_t tfpy_type_of(uint64_t o) { return TF_ID(Py_TYPE((PyObject *)(uintptr_t)o)); }
uint64_t tfpy_flags_of(uint64_t o) { return PyType_GetFlags(Py_TYPE((PyObject *)(uintptr_t)o)); }
bool tfpy_is_float(uint64_t o) { return PyFloat_Check((PyObject *)(uintptr_t)o); }
const char *tfpy_format_of(const Py_buffer *view) { return view->format ? view->format : "B"; }

void tfpy_release(void)
{
    if (tfpy_current()) {
        tf_running->released = PyEval_SaveThread();
    }
}

void tfpy_acquire(void)
{
    if (tf_running != NULL && tf_running->released != NULL) {
        tf_lock(TF_ID(tf_running));
    }
}
