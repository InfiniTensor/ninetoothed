"""Compiled C++ fast-path launcher for Triton CUDA/Iluvatar kernels.

Validates PyTorch tensor metadata (dtype, device, shape, strides, alignment,
aliasing) directly via ``THPVariable_Unpack`` in C++ and issues the primed
``CUfunction`` via either a 1-node ``CUgraphExec`` (updated in-place with
``cuGraphExecKernelNodeSetParams`` when the stream is idle and not capturing)
or direct ``cuLaunchKernel`` (when the stream is busy or capturing).
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path

from ninetoothed.compiler.cache import CACHE_DIR, atomic_write_bytes, cache_lock
from ninetoothed.compiler.layout_runtime import memory_spans_overlap, tensor_memory_span

_MAX_CALL_ARGS = 32
_MAX_NDIM = 8
_MAX_KPARAMS = 64

_ARG_TENSOR = 0
_ARG_INT = 1
_ARG_BOOL = 2
_ARG_FLOAT = 3
_ARG_NONE = 4

_SRC_LITERAL = 0
_SRC_TENSOR_PTR = 1

_EXTENSION = None
_EXTENSION_LOADED = False

_CPP_SOURCE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#ifdef NINETOOTHED_MUSA
#include <torch_musa/csrc/core/MUSAStream.h>
#include <musa.h>
#define NT_RESULT MUresult
#define NT_SUCCESS MUSA_SUCCESS
#define NT_FUNC MUfunction
#define NT_STREAM MUstream
#define NT_GRAPH MUgraph
#define NT_GRAPH_NODE MUgraphNode
#define NT_GRAPH_EXEC MUgraphExec
#define NT_KERNEL_NODE_PARAMS MUSA_KERNEL_NODE_PARAMS_v2
#define NT_CAPTURE_STATUS MUstreamCaptureStatus
#define NT_CAPTURE_NONE MU_STREAM_CAPTURE_STATUS_NONE
#define NT_DEVICE_TYPE c10::DeviceType::PrivateUse1
#define NT_CURRENT_DEVICE() static_cast<int>(c10::musa::current_device())
#define NT_CURRENT_STREAM(dev) \
    reinterpret_cast<MUstream>(c10::musa::getCurrentMUSAStream(dev).stream())
#else
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#define NT_RESULT CUresult
#define NT_SUCCESS CUDA_SUCCESS
#define NT_FUNC CUfunction
#define NT_STREAM CUstream
#define NT_GRAPH CUgraph
#define NT_GRAPH_NODE CUgraphNode
#define NT_GRAPH_EXEC CUgraphExec
#define NT_KERNEL_NODE_PARAMS CUDA_KERNEL_NODE_PARAMS
#define NT_CAPTURE_STATUS CUstreamCaptureStatus
#define NT_CAPTURE_NONE CU_STREAM_CAPTURE_STATUS_NONE
#define NT_DEVICE_TYPE c10::DeviceType::CUDA
#define NT_CURRENT_DEVICE() static_cast<int>(c10::cuda::current_device())
#define NT_CURRENT_STREAM(dev) \
    reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(dev).stream())
#endif
#include <cstdint>
#include <cstring>
#include <dlfcn.h>

static constexpr int MAX_CALL_ARGS = 32;
static constexpr int MAX_NDIM = 8;
static constexpr int MAX_KPARAMS = 64;

static constexpr int ARG_TENSOR = 0;
static constexpr int ARG_INT = 1;
static constexpr int ARG_BOOL = 2;
static constexpr int ARG_FLOAT = 3;
static constexpr int ARG_NONE = 4;

static constexpr int SRC_LITERAL = 0;
static constexpr int SRC_TENSOR_PTR = 1;

typedef NT_RESULT (*ntLaunchKernel_fn)(
    NT_FUNC, unsigned, unsigned, unsigned,
    unsigned, unsigned, unsigned, unsigned,
    NT_STREAM, void**, void**);
typedef NT_RESULT (*ntStreamQuery_fn)(NT_STREAM);
typedef NT_RESULT (*ntStreamIsCapturing_fn)(NT_STREAM, NT_CAPTURE_STATUS*);
typedef NT_RESULT (*ntGraphCreate_fn)(NT_GRAPH*, unsigned);
typedef NT_RESULT (*ntGraphAddKernelNode_fn)(
    NT_GRAPH_NODE*, NT_GRAPH, const NT_GRAPH_NODE*, size_t,
    const NT_KERNEL_NODE_PARAMS*);
#ifdef NINETOOTHED_MUSA
typedef NT_RESULT (*ntGraphInstantiate_fn)(
    NT_GRAPH_EXEC*, NT_GRAPH, unsigned long long);
#else
typedef NT_RESULT (*ntGraphInstantiate_fn)(
    NT_GRAPH_EXEC*, NT_GRAPH, NT_GRAPH_NODE*, char*, size_t);
#endif
typedef NT_RESULT (*ntGraphExecKernelNodeSetParams_fn)(
    NT_GRAPH_EXEC, NT_GRAPH_NODE, const NT_KERNEL_NODE_PARAMS*);
typedef NT_RESULT (*ntGraphLaunch_fn)(NT_GRAPH_EXEC, NT_STREAM);
typedef NT_RESULT (*ntGraphExecDestroy_fn)(NT_GRAPH_EXEC);
typedef NT_RESULT (*ntGraphDestroy_fn)(NT_GRAPH);

static ntLaunchKernel_fn p_ntLaunchKernel = nullptr;
static ntStreamQuery_fn p_ntStreamQuery = nullptr;
static ntStreamIsCapturing_fn p_ntStreamIsCapturing = nullptr;
static ntGraphCreate_fn p_ntGraphCreate = nullptr;
static ntGraphAddKernelNode_fn p_ntGraphAddKernelNode = nullptr;
static ntGraphInstantiate_fn p_ntGraphInstantiate = nullptr;
static ntGraphExecKernelNodeSetParams_fn p_ntGraphExecKernelNodeSetParams = nullptr;
static ntGraphLaunch_fn p_ntGraphLaunch = nullptr;
static ntGraphExecDestroy_fn p_ntGraphExecDestroy = nullptr;
static ntGraphDestroy_fn p_ntGraphDestroy = nullptr;

static int g_shutting_down = 0;

struct FastPlanObj;

struct ActiveGraphSlot {
    FastPlanObj *owner;
    NT_GRAPH graph;
    NT_GRAPH_NODE node;
    NT_GRAPH_EXEC exec;
};

static constexpr int MAX_DEVICES = 16;
static constexpr int GRAPH_LRU_SLOTS = 4;
static constexpr int DISPATCH_PLAN_SLOTS = 4;

struct DeviceGraphCache {
    ActiveGraphSlot slots[GRAPH_LRU_SLOTS];
    uint64_t tick;
    uint64_t last_used[GRAPH_LRU_SLOTS];
};

static DeviceGraphCache g_graph_caches[MAX_DEVICES] = {};

static void destroy_one_slot(ActiveGraphSlot &slot) {
    if (!g_shutting_down) {
        if (slot.exec != nullptr && p_ntGraphExecDestroy != nullptr) {
            p_ntGraphExecDestroy(slot.exec);
        }
        if (slot.graph != nullptr && p_ntGraphDestroy != nullptr) {
            p_ntGraphDestroy(slot.graph);
        }
    }
    slot.owner = nullptr;
    slot.graph = nullptr;
    slot.node = nullptr;
    slot.exec = nullptr;
}

static void evict_plan_from_graph_cache(int dev_idx, FastPlanObj *plan) {
    if (dev_idx < 0 || dev_idx >= MAX_DEVICES) {
        return;
    }
    DeviceGraphCache &cache = g_graph_caches[dev_idx];
    for (int s = 0; s < GRAPH_LRU_SLOTS; ++s) {
        if (cache.slots[s].owner == plan) {
            destroy_one_slot(cache.slots[s]);
            cache.last_used[s] = 0;
        }
    }
}

static ActiveGraphSlot *acquire_graph_slot(int dev_idx, FastPlanObj *plan, bool *is_hit) {
    DeviceGraphCache &cache = g_graph_caches[dev_idx];
    int lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int s = 0; s < GRAPH_LRU_SLOTS; ++s) {
        if (cache.slots[s].owner == plan && cache.slots[s].exec != nullptr) {
            cache.last_used[s] = ++cache.tick;
            *is_hit = true;
            return &cache.slots[s];
        }
        if (cache.slots[s].owner == nullptr) {
            lru_idx = s;
            lru_tick = 0;
        } else if (cache.last_used[s] < lru_tick) {
            lru_tick = cache.last_used[s];
            lru_idx = s;
        }
    }
    destroy_one_slot(cache.slots[lru_idx]);
    cache.last_used[lru_idx] = ++cache.tick;
    *is_hit = false;
    return &cache.slots[lru_idx];
}

static bool load_driver_symbols() {
    if (p_ntLaunchKernel != nullptr) {
        return true;
    }
#ifdef NINETOOTHED_MUSA
    void *h = dlopen("libmusa.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        h = dlopen("libmusa.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!h) {
        return false;
    }
    p_ntLaunchKernel = (ntLaunchKernel_fn)dlsym(h, "muLaunchKernel");
    p_ntStreamQuery = (ntStreamQuery_fn)dlsym(h, "muStreamQuery");
    p_ntStreamIsCapturing = (ntStreamIsCapturing_fn)dlsym(h, "muStreamIsCapturing");
    p_ntGraphCreate = (ntGraphCreate_fn)dlsym(h, "muGraphCreate");
    p_ntGraphAddKernelNode = (ntGraphAddKernelNode_fn)dlsym(h, "muGraphAddKernelNode_v2");
    p_ntGraphInstantiate = (ntGraphInstantiate_fn)dlsym(h, "muGraphInstantiateWithFlags");
    p_ntGraphExecKernelNodeSetParams =
        (ntGraphExecKernelNodeSetParams_fn)dlsym(h, "muGraphExecKernelNodeSetParams_v2");
    p_ntGraphLaunch = (ntGraphLaunch_fn)dlsym(h, "muGraphLaunch");
    p_ntGraphExecDestroy = (ntGraphExecDestroy_fn)dlsym(h, "muGraphExecDestroy");
    p_ntGraphDestroy = (ntGraphDestroy_fn)dlsym(h, "muGraphDestroy");
#else
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        h = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!h) {
        return false;
    }
    p_ntLaunchKernel = (ntLaunchKernel_fn)dlsym(h, "cuLaunchKernel");
    p_ntStreamQuery = (ntStreamQuery_fn)dlsym(h, "cuStreamQuery");
    p_ntStreamIsCapturing = (ntStreamIsCapturing_fn)dlsym(h, "cuStreamIsCapturing");
    p_ntGraphCreate = (ntGraphCreate_fn)dlsym(h, "cuGraphCreate");
    p_ntGraphAddKernelNode = (ntGraphAddKernelNode_fn)dlsym(h, "cuGraphAddKernelNode");
    p_ntGraphInstantiate = (ntGraphInstantiate_fn)dlsym(h, "cuGraphInstantiate");
    p_ntGraphExecKernelNodeSetParams =
        (ntGraphExecKernelNodeSetParams_fn)dlsym(h, "cuGraphExecKernelNodeSetParams");
    p_ntGraphLaunch = (ntGraphLaunch_fn)dlsym(h, "cuGraphLaunch");
    p_ntGraphExecDestroy = (ntGraphExecDestroy_fn)dlsym(h, "cuGraphExecDestroy");
    p_ntGraphDestroy = (ntGraphDestroy_fn)dlsym(h, "cuGraphDestroy");
#endif
    return p_ntLaunchKernel != nullptr;
}

struct CallArgSpec {
    int kind;
    int exp_dtype;
    int exp_ndim;
    int64_t exp_sizes[MAX_NDIM];
    int64_t exp_strides[MAX_NDIM];
    uint64_t align_mask;
    int64_t span_lo;
    int64_t span_hi;
    int64_t exp_i64;
    uint64_t exp_u64;
};

struct FastPlanObj {
    PyObject_HEAD
    PyObject *keepalive;
    int device_index;
    int nargs;
    int output_arg_index;
    int use_graph;
    uint32_t output_mask;
    uint32_t tensor_mask;
    uint32_t aliased_mask[MAX_CALL_ARGS];
    CallArgSpec call_args[MAX_CALL_ARGS];

    unsigned gx, gy, gz;
    unsigned bx, by, bz;
    unsigned smem;
    NT_FUNC func;

    int n_kparams;
    int kparam_src[MAX_KPARAMS];
    int kparam_arg_idx[MAX_KPARAMS];
    uint64_t base_storage[MAX_KPARAMS];

    uint64_t graph_storage[MAX_KPARAMS];
    void *graph_kparams[MAX_KPARAMS];
    NT_KERNEL_NODE_PARAMS nparams;
};

static inline bool try_execute_plan(
    FastPlanObj *plan,
    PyObject *const *args,
    Py_ssize_t nargs,
    PyObject **out_result
);

static PyObject *FastPlan_execute(PyObject *self, PyObject *args) {
    const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    if (nargs > MAX_CALL_ARGS) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    PyObject *argv[MAX_CALL_ARGS];
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        argv[i] = PyTuple_GET_ITEM(args, i);
    }
    PyObject *result = nullptr;
    if (!try_execute_plan(reinterpret_cast<FastPlanObj *>(self), argv, nargs, &result)) {
        // The plan was built for a different call; the caller keeps its own
        // path instead of guessing that nothing had to run.
        Py_RETURN_NOTIMPLEMENTED;
    }
    return result;
}

static PyMethodDef FastPlanMethods[] = {
    {"execute", FastPlan_execute, METH_VARARGS, ""},
    {nullptr, nullptr, 0, nullptr},
};

static void FastPlan_dealloc(FastPlanObj *self) {
    evict_plan_from_graph_cache(self->device_index, self);
    Py_XDECREF(self->keepalive);
    PyObject_Del(self);
}

static PyTypeObject FastPlanType = {PyVarObject_HEAD_INIT(nullptr, 0)};

static inline bool try_execute_plan(
    FastPlanObj *plan,
    PyObject *const *args,
    Py_ssize_t nargs,
    PyObject **out_result
) {
    if (nargs != plan->nargs) {
        return false;
    }

    uint64_t ptrs[MAX_CALL_ARGS];
    uint64_t span_starts[MAX_CALL_ARGS];
    uint64_t span_ends[MAX_CALL_ARGS];

    const int dev_idx = plan->device_index;
    if (NT_CURRENT_DEVICE() != dev_idx) {
        return false;
    }

    for (int i = 0; i < plan->nargs; ++i) {
        const CallArgSpec &spec = plan->call_args[i];
        PyObject *obj = args[i];
        switch (spec.kind) {
            case ARG_TENSOR: {
                if (!THPVariable_Check(obj)) {
                    return false;
                }
                const at::Tensor &t = THPVariable_Unpack(obj);
                if (static_cast<int>(t.scalar_type()) != spec.exp_dtype ||
                    t.device().type() != NT_DEVICE_TYPE ||
                    static_cast<int>(t.device().index()) != dev_idx ||
                    t.dim() != spec.exp_ndim) {
                    return false;
                }
                const auto sizes = t.sizes();
                const auto strides = t.strides();
                for (int d = 0; d < spec.exp_ndim; ++d) {
                    if (sizes[d] != spec.exp_sizes[d] ||
                        strides[d] != spec.exp_strides[d]) {
                        return false;
                    }
                }
                const uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
                if ((ptr & spec.align_mask) != 0) {
                    return false;
                }
                ptrs[i] = ptr;
                span_starts[i] = static_cast<uint64_t>(static_cast<int64_t>(ptr) + spec.span_lo);
                span_ends[i] = static_cast<uint64_t>(static_cast<int64_t>(ptr) + spec.span_hi);
                break;
            }
            case ARG_INT: {
                if (!PyLong_CheckExact(obj)) {
                    return false;
                }
                int overflow = 0;
                long long val = PyLong_AsLongLongAndOverflow(obj, &overflow);
                if (overflow || (val == -1 && PyErr_Occurred())) {
                    PyErr_Clear();
                    return false;
                }
                if (static_cast<int64_t>(val) != spec.exp_i64) {
                    return false;
                }
                break;
            }
            case ARG_BOOL: {
                if (!PyBool_Check(obj)) {
                    return false;
                }
                if ((obj == Py_True ? 1 : 0) != spec.exp_i64) {
                    return false;
                }
                break;
            }
            case ARG_FLOAT: {
                if (!PyFloat_CheckExact(obj)) {
                    return false;
                }
                double d = PyFloat_AS_DOUBLE(obj);
                uint64_t bits = 0;
                std::memcpy(&bits, &d, sizeof(bits));
                if (bits != spec.exp_u64) {
                    return false;
                }
                break;
            }
            case ARG_NONE: {
                if (obj != Py_None) {
                    return false;
                }
                break;
            }
            default:
                return false;
        }
    }

    // Verify alias contract between every output tensor and every other tensor.
    uint32_t outs = plan->output_mask;
    while (outs != 0) {
        const int o = __builtin_ctz(outs);
        outs &= (outs - 1);
        const uint32_t expected_alias = plan->aliased_mask[o];
        const uint64_t o_ptr = ptrs[o];
        const uint64_t o_start = span_starts[o];
        const uint64_t o_end = span_ends[o];
        uint32_t others = plan->tensor_mask & ~(1u << o);
        while (others != 0) {
            const int j = __builtin_ctz(others);
            others &= (others - 1);
            if ((expected_alias >> j) & 1u) {
                if (ptrs[j] != o_ptr) {
                    return false;
                }
            } else {
                if (o_start < span_ends[j] && span_starts[j] < o_end) {
                    return false;
                }
            }
        }
    }

    NT_STREAM stream = NT_CURRENT_STREAM(dev_idx);

    bool launched = false;
    if (plan->use_graph && dev_idx >= 0 && dev_idx < MAX_DEVICES &&
        p_ntStreamIsCapturing != nullptr && p_ntStreamQuery != nullptr &&
        p_ntGraphCreate != nullptr && p_ntGraphAddKernelNode != nullptr &&
        p_ntGraphInstantiate != nullptr &&
        p_ntGraphExecKernelNodeSetParams != nullptr && p_ntGraphLaunch != nullptr) {
        NT_CAPTURE_STATUS cap = NT_CAPTURE_NONE;
        if (p_ntStreamIsCapturing(stream, &cap) == NT_SUCCESS &&
            cap == NT_CAPTURE_NONE &&
            p_ntStreamQuery(stream) == NT_SUCCESS) {
            bool is_hit = false;
            ActiveGraphSlot *slot = acquire_graph_slot(dev_idx, plan, &is_hit);
            if (!is_hit) {
                for (int p = 0; p < plan->n_kparams; ++p) {
                    if (plan->kparam_src[p] == SRC_TENSOR_PTR) {
                        plan->graph_storage[p] = ptrs[plan->kparam_arg_idx[p]];
                    } else {
                        plan->graph_storage[p] = plan->base_storage[p];
                    }
                }
                if (p_ntGraphCreate(&slot->graph, 0) == NT_SUCCESS &&
                    p_ntGraphAddKernelNode(
                        &slot->node, slot->graph, nullptr, 0, &plan->nparams) == NT_SUCCESS &&
#ifdef NINETOOTHED_MUSA
                    p_ntGraphInstantiate(&slot->exec, slot->graph, 0) == NT_SUCCESS
#else
                    p_ntGraphInstantiate(
                        &slot->exec, slot->graph, nullptr, nullptr, 0) == NT_SUCCESS
#endif
                ) {
                    slot->owner = plan;
                } else {
                    destroy_one_slot(*slot);
                }
            } else {
                bool changed = false;
                for (int p = 0; p < plan->n_kparams; ++p) {
                    if (plan->kparam_src[p] == SRC_TENSOR_PTR) {
                        uint64_t ptr = ptrs[plan->kparam_arg_idx[p]];
                        if (plan->graph_storage[p] != ptr) {
                            plan->graph_storage[p] = ptr;
                            changed = true;
                        }
                    }
                }
                if (changed &&
                    p_ntGraphExecKernelNodeSetParams(
                        slot->exec, slot->node, &plan->nparams) != NT_SUCCESS) {
                    destroy_one_slot(*slot);
                }
            }
            if (slot->owner == plan && slot->exec != nullptr &&
                p_ntGraphLaunch(slot->exec, stream) == NT_SUCCESS) {
                launched = true;
            }
        }
    }

    if (!launched) {
        uint64_t local_storage[MAX_KPARAMS];
        void *local_kparams[MAX_KPARAMS];
        for (int p = 0; p < plan->n_kparams; ++p) {
            if (plan->kparam_src[p] == SRC_TENSOR_PTR) {
                local_storage[p] = ptrs[plan->kparam_arg_idx[p]];
            } else {
                local_storage[p] = plan->base_storage[p];
            }
            local_kparams[p] = &local_storage[p];
        }
        NT_RESULT lr = p_ntLaunchKernel(
            plan->func,
            plan->gx, plan->gy, plan->gz,
            plan->bx, plan->by, plan->bz,
            plan->smem,
            stream,
            local_kparams,
            nullptr);
        if (lr != NT_SUCCESS) {
            return false;
        }
    }

    if (plan->output_arg_index >= 0) {
        PyObject *ret = args[plan->output_arg_index];
        Py_INCREF(ret);
        *out_result = ret;
    } else {
        Py_INCREF(Py_None);
        *out_result = Py_None;
    }
    return true;
}

struct FastDispatcherObj {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    PyObject *fallback;
    FastPlanObj *plans[DISPATCH_PLAN_SLOTS];
    int n_plans;
};

static PyObject *dispatcher_vectorcall(
    PyObject *callable,
    PyObject *const *args,
    size_t nargsf,
    PyObject *kwnames
) {
    FastDispatcherObj *self = reinterpret_cast<FastDispatcherObj *>(callable);
    if (kwnames == nullptr && self->n_plans > 0) {
        Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
        PyObject *result = nullptr;
        for (int i = 0; i < self->n_plans; ++i) {
            if (try_execute_plan(self->plans[i], args, nargs, &result)) {
                if (i > 0) {
                    FastPlanObj *hit = self->plans[i];
                    for (int j = i; j > 0; --j) {
                        self->plans[j] = self->plans[j - 1];
                    }
                    self->plans[0] = hit;
                }
                return result;
            }
        }
    }
    return PyObject_Vectorcall(self->fallback, args, nargsf, kwnames);
}

static void FastDispatcher_dealloc(FastDispatcherObj *self) {
    Py_XDECREF(self->fallback);
    for (int i = 0; i < self->n_plans; ++i) {
        Py_XDECREF(self->plans[i]);
        self->plans[i] = nullptr;
    }
    self->n_plans = 0;
    PyObject_Del(self);
}

static PyObject *FastDispatcher_set_plan(FastDispatcherObj *self, PyObject *arg) {
    if (arg == Py_None) {
        for (int i = 0; i < self->n_plans; ++i) {
            Py_XDECREF(self->plans[i]);
            self->plans[i] = nullptr;
        }
        self->n_plans = 0;
        Py_RETURN_NONE;
    }
    if (Py_TYPE(arg) != &FastPlanType) {
        PyErr_SetString(PyExc_TypeError, "Expected FastPlan or None.");
        return nullptr;
    }
    FastPlanObj *plan = reinterpret_cast<FastPlanObj *>(arg);
    for (int i = 0; i < self->n_plans; ++i) {
        if (self->plans[i] == plan) {
            for (int j = i; j > 0; --j) {
                self->plans[j] = self->plans[j - 1];
            }
            self->plans[0] = plan;
            Py_RETURN_NONE;
        }
    }
    Py_INCREF(plan);
    if (self->n_plans == DISPATCH_PLAN_SLOTS) {
        Py_XDECREF(self->plans[DISPATCH_PLAN_SLOTS - 1]);
        for (int j = DISPATCH_PLAN_SLOTS - 1; j > 0; --j) {
            self->plans[j] = self->plans[j - 1];
        }
        self->plans[0] = plan;
    } else {
        for (int j = self->n_plans; j > 0; --j) {
            self->plans[j] = self->plans[j - 1];
        }
        self->plans[0] = plan;
        self->n_plans += 1;
    }
    Py_RETURN_NONE;
}

static PyMethodDef FastDispatcher_methods[] = {
    {"set_plan", (PyCFunction)FastDispatcher_set_plan, METH_O, ""},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject FastDispatcherType = {PyVarObject_HEAD_INIT(nullptr, 0)};

static PyObject *make_dispatcher(PyObject *self, PyObject *fallback) {
    if (!PyCallable_Check(fallback)) {
        PyErr_SetString(PyExc_TypeError, "fallback must be callable.");
        return nullptr;
    }
    FastDispatcherObj *obj = PyObject_New(FastDispatcherObj, &FastDispatcherType);
    if (!obj) {
        return nullptr;
    }
    obj->vectorcall = dispatcher_vectorcall;
    Py_INCREF(fallback);
    obj->fallback = fallback;
    for (int i = 0; i < DISPATCH_PLAN_SLOTS; ++i) {
        obj->plans[i] = nullptr;
    }
    obj->n_plans = 0;
    return reinterpret_cast<PyObject *>(obj);
}

static PyObject *make_fast_plan(PyObject *self, PyObject *args) {
    PyObject *keepalive;
    int device_index;
    unsigned gx, gy, gz, bx, by, bz, smem;
    unsigned long long func_ptr;
    int output_arg_index;
    int use_graph;
    PyObject *call_specs_seq;
    PyObject *kparam_specs_seq;

    if (!PyArg_ParseTuple(
            args, "OiIIIIIIIKiiOO",
            &keepalive, &device_index,
            &gx, &gy, &gz, &bx, &by, &bz, &smem,
            &func_ptr, &output_arg_index, &use_graph,
            &call_specs_seq, &kparam_specs_seq)) {
        return nullptr;
    }

    if (!PyTuple_Check(call_specs_seq) || !PyTuple_Check(kparam_specs_seq)) {
        PyErr_SetString(PyExc_TypeError, "Expected tuple specs.");
        return nullptr;
    }

    Py_ssize_t nargs = PyTuple_GET_SIZE(call_specs_seq);
    Py_ssize_t n_kparams = PyTuple_GET_SIZE(kparam_specs_seq);
    if (nargs < 0 || n_kparams < 0 || nargs > MAX_CALL_ARGS || n_kparams > MAX_KPARAMS) {
        PyErr_SetString(PyExc_ValueError, "FastPlan argument count out of range.");
        return nullptr;
    }

    FastPlanObj *plan = PyObject_New(FastPlanObj, &FastPlanType);
    if (!plan) {
        return nullptr;
    }
    std::memset(
        reinterpret_cast<char *>(plan) + sizeof(PyObject),
        0,
        sizeof(FastPlanObj) - sizeof(PyObject));

    Py_INCREF(keepalive);
    plan->keepalive = keepalive;
    plan->device_index = device_index;
    plan->nargs = static_cast<int>(nargs);
    plan->output_arg_index = output_arg_index;
    plan->use_graph = use_graph;
    plan->gx = gx; plan->gy = gy; plan->gz = gz;
    plan->bx = bx; plan->by = by; plan->bz = bz;
    plan->smem = smem;
    plan->func = reinterpret_cast<NT_FUNC>(func_ptr);
    plan->n_kparams = static_cast<int>(n_kparams);

    for (Py_ssize_t i = 0; i < nargs; ++i) {
        PyObject *item = PyTuple_GET_ITEM(call_specs_seq, i);
        int kind = 0;
        PyObject *val = nullptr;
        unsigned long long align_mask = 0;
        long long span_lo = 0, span_hi = 0;
        int is_output = 0;
        unsigned int aliased_mask = 0;
        if (!PyArg_ParseTuple(
                item, "iOKLLiI",
                &kind, &val, &align_mask, &span_lo, &span_hi, &is_output, &aliased_mask)) {
            Py_DECREF(plan);
            return nullptr;
        }
        CallArgSpec &spec = plan->call_args[i];
        spec.kind = kind;
        spec.align_mask = align_mask;
        spec.span_lo = span_lo;
        spec.span_hi = span_hi;
        if (is_output) {
            plan->output_mask |= (1u << i);
            plan->aliased_mask[i] = aliased_mask;
        }
        if (kind == ARG_TENSOR) {
            if (!THPVariable_Check(val)) {
                Py_DECREF(plan);
                PyErr_SetString(PyExc_TypeError, "Expected torch.Tensor.");
                return nullptr;
            }
            const at::Tensor &t = THPVariable_Unpack(val);
            int ndim = static_cast<int>(t.dim());
            if (ndim < 1 || ndim > MAX_NDIM) {
                Py_DECREF(plan);
                PyErr_SetString(PyExc_ValueError, "Unsupported tensor ndim.");
                return nullptr;
            }
            plan->tensor_mask |= (1u << i);
            spec.exp_dtype = static_cast<int>(t.scalar_type());
            spec.exp_ndim = ndim;
            for (int d = 0; d < ndim; ++d) {
                spec.exp_sizes[d] = t.size(d);
                spec.exp_strides[d] = t.stride(d);
            }
        } else if (kind == ARG_INT || kind == ARG_BOOL) {
            spec.exp_i64 = PyLong_AsLongLong(val);
            if (spec.exp_i64 == -1 && PyErr_Occurred()) {
                Py_DECREF(plan);
                return nullptr;
            }
        } else if (kind == ARG_FLOAT) {
            double d = PyFloat_AsDouble(val);
            if (d == -1.0 && PyErr_Occurred()) {
                Py_DECREF(plan);
                return nullptr;
            }
            std::memcpy(&spec.exp_u64, &d, sizeof(spec.exp_u64));
        }
    }

    for (Py_ssize_t p = 0; p < n_kparams; ++p) {
        PyObject *item = PyTuple_GET_ITEM(kparam_specs_seq, p);
        int src = 0, arg_idx = -1;
        unsigned long long init_u64 = 0;
        if (!PyArg_ParseTuple(item, "iiK", &src, &arg_idx, &init_u64)) {
            Py_DECREF(plan);
            return nullptr;
        }
        plan->kparam_src[p] = src;
        plan->kparam_arg_idx[p] = arg_idx;
        plan->base_storage[p] = init_u64;
        plan->graph_storage[p] = init_u64;
        plan->graph_kparams[p] = &plan->graph_storage[p];
    }

    plan->nparams.func = plan->func;
    plan->nparams.gridDimX = gx;
    plan->nparams.gridDimY = gy;
    plan->nparams.gridDimZ = gz;
    plan->nparams.blockDimX = bx;
    plan->nparams.blockDimY = by;
    plan->nparams.blockDimZ = bz;
    plan->nparams.sharedMemBytes = smem;
    plan->nparams.kernelParams = plan->graph_kparams;
    plan->nparams.extra = nullptr;

    return reinterpret_cast<PyObject *>(plan);
}

static PyObject *mark_shutdown(PyObject *self, PyObject *Py_UNUSED(ignored)) {
    g_shutting_down = 1;
    Py_RETURN_NONE;
}

static PyMethodDef ModuleMethods[] = {
    {"make_dispatcher", make_dispatcher, METH_O, ""},
    {"make_fast_plan", make_fast_plan, METH_VARARGS, ""},
    {"mark_shutdown", mark_shutdown, METH_NOARGS, ""},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef ModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_ninetoothed_triton_fast",
    nullptr,
    -1,
    ModuleMethods,
};

PyMODINIT_FUNC PyInit__ninetoothed_triton_fast(void) {
    if (!load_driver_symbols()) {
        PyErr_SetString(PyExc_RuntimeError, "GPU driver launch symbols unavailable.");
        return nullptr;
    }

    FastPlanType.tp_name = "_ninetoothed_triton_fast.FastPlan";
    FastPlanType.tp_basicsize = sizeof(FastPlanObj);
    FastPlanType.tp_dealloc = (destructor)FastPlan_dealloc;
    FastPlanType.tp_methods = FastPlanMethods;
    FastPlanType.tp_flags = Py_TPFLAGS_DEFAULT;
    if (PyType_Ready(&FastPlanType) < 0) {
        return nullptr;
    }

    FastDispatcherType.tp_name = "_ninetoothed_triton_fast.FastDispatcher";
    FastDispatcherType.tp_basicsize = sizeof(FastDispatcherObj);
    FastDispatcherType.tp_dealloc = (destructor)FastDispatcher_dealloc;
    FastDispatcherType.tp_vectorcall_offset = offsetof(FastDispatcherObj, vectorcall);
    FastDispatcherType.tp_call = PyVectorcall_Call;
    FastDispatcherType.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
    FastDispatcherType.tp_methods = FastDispatcher_methods;
    if (PyType_Ready(&FastDispatcherType) < 0) {
        return nullptr;
    }

    return PyModule_Create(&ModuleDef);
}
"""


def _driver_include_dirs(*, is_musa: bool = False) -> list[str]:
    dirs: list[str] = []
    candidates: list[str] = []

    if is_musa:
        for env_var in ("MUSA_HOME", "MUSA_PATH"):
            val = os.environ.get(env_var)
            if val:
                candidates.append(os.path.join(val, "include"))
        candidates.append("/usr/local/musa/include")
    else:
        try:
            from triton import knobs

            iluvatar = getattr(knobs, "iluvatar", None)
            libcuda_path = getattr(iluvatar, "libcuda_path", None)
            if libcuda_path:
                candidates.append(os.path.join(libcuda_path, "include"))
        except Exception:
            pass

        for env_var in ("CUDA_HOME", "CUDA_PATH", "COREX_HOME"):
            val = os.environ.get(env_var)
            if val:
                candidates.append(os.path.join(val, "include"))

        candidates.extend(["/usr/local/corex/include", "/usr/local/cuda/include"])

    for path in candidates:
        if path and os.path.isdir(path) and path not in dirs:
            dirs.append(path)

    return dirs


def get_extension():
    """Return the compiled C++ fast-launcher module, or ``None`` if unavailable."""
    global _EXTENSION, _EXTENSION_LOADED

    if _EXTENSION_LOADED:
        return _EXTENSION

    _EXTENSION_LOADED = True

    if os.environ.get("NINETOOTHED_TRITON_FAST_CPP", "1") == "0":
        return None

    try:
        import torch
        from torch.utils import cpp_extension

        is_musa = bool(
            getattr(torch, "musa", None) is not None and torch.musa.is_available()
        )
        if not is_musa and not torch.cuda.is_available():
            return None

        cxx = shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            return None

        abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 0))
        backend_tag = "musa" if is_musa else "cuda"
        key_src = (
            f"{_CPP_SOURCE}|{backend_tag}|{sys.version_info[:2]}|{torch.__version__}|{abi}"
        ).encode("utf-8")
        digest = hashlib.sha256(key_src).hexdigest()[:16]
        cache_dir = CACHE_DIR / "fast_triton_launcher"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"_ninetoothed_triton_fast_{digest}.so"

        if not so_path.is_file():
            with cache_lock(so_path):
                if not so_path.is_file():
                    cpp_path = cache_dir / f"_ninetoothed_triton_fast_{digest}.cpp"
                    tmp_so = cache_dir / f"_ninetoothed_triton_fast_{digest}.{os.getpid()}.tmp.so"
                    atomic_write_bytes(cpp_path, _CPP_SOURCE.encode("utf-8"))
                    inc_py = sysconfig.get_path("include")
                    incs = [f"-I{inc_py}"]
                    incs.extend(f"-I{p}" for p in _driver_include_dirs(is_musa=is_musa))
                    incs.extend(f"-I{p}" for p in cpp_extension.include_paths())
                    libs = []
                    for p in cpp_extension.library_paths():
                        libs.append(f"-L{p}")
                        libs.append(f"-Wl,-rpath,{p}")
                    defines = [f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
                    if is_musa:
                        defines.append("-DNINETOOTHED_MUSA=1")
                        link_libs = [
                            "-ltorch_python",
                            "-lmusa_python",
                            "-ltorch_cpu",
                            "-lc10",
                            "-ldl",
                        ]
                    else:
                        link_libs = [
                            "-ltorch_python",
                            "-ltorch_cuda",
                            "-ltorch_cpu",
                            "-lc10_cuda",
                            "-lc10",
                            "-ldl",
                        ]
                    cmd = [
                        cxx,
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-std=c++17",
                        *defines,
                        *incs,
                        str(cpp_path),
                        *libs,
                        *link_libs,
                        "-o",
                        str(tmp_so),
                    ]
                    subprocess.check_call(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    os.replace(tmp_so, so_path)

        spec = importlib.util.spec_from_file_location(
            "_ninetoothed_triton_fast", str(so_path)
        )
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        atexit.register(module.mark_shutdown)
        _EXTENSION = module
        return module
    except Exception:
        if os.environ.get("NINETOOTHED_TRITON_FAST_DEBUG"):
            import traceback

            traceback.print_exc()
        return None


def wrap_dispatcher(fallback):
    """Wrap ``fallback`` in a C++ ``FastDispatcher`` when available."""
    ext = get_extension()
    if ext is None:
        return fallback
    return ext.make_dispatcher(fallback)


def _pack_scalar_u64(sig_type: str, value) -> int | None:
    if sig_type == "i1":
        return 1 if bool(value) else 0
    if sig_type == "i8":
        return struct.unpack("<B", struct.pack("<b", int(value)))[0]
    if sig_type == "u8":
        return int(value) & 0xFF
    if sig_type == "i16":
        return struct.unpack("<H", struct.pack("<h", int(value)))[0]
    if sig_type == "u16":
        return int(value) & 0xFFFF
    if sig_type == "i32":
        return struct.unpack("<I", struct.pack("<i", int(value)))[0]
    if sig_type == "u32":
        return int(value) & 0xFFFFFFFF
    if sig_type == "i64":
        return struct.unpack("<Q", struct.pack("<q", int(value)))[0]
    if sig_type == "u64":
        return int(value) & 0xFFFFFFFFFFFFFFFF
    if sig_type == "fp32":
        return struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if sig_type == "fp64":
        return struct.unpack("<Q", struct.pack("<d", float(value)))[0]
    if sig_type == "fp16":
        return struct.unpack("<H", struct.pack("<e", float(value)))[0]
    if sig_type == "bf16":
        return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16
    return None


def build_fast_plan(
    compiled,
    grid,
    template,
    bound,
    args,
    kwargs,
    abi,
    device: int,
    call_ref_cls,
    literal_cls,
):
    """Build a C++ ``FastPlan`` for a primed Triton ``CompiledKernel``."""
    ext = get_extension()
    if ext is None or kwargs or abi is None:
        return None

    try:
        import torch
    except ImportError:
        return None

    meta = getattr(compiled, "metadata", None)
    src = getattr(compiled, "src", None)
    if meta is None or src is None:
        return None

    if getattr(meta, "global_scratch_size", 0) != 0:
        return None
    if getattr(meta, "profile_scratch_size", 0) != 0:
        return None
    if getattr(meta, "num_ctas", 1) != 1:
        return None
    if getattr(meta, "launch_cooperative_grid", False):
        return None
    if getattr(meta, "launch_pdl", False):
        return None
    if getattr(meta, "tensordesc_meta", None):
        return None

    signature = getattr(src, "signature", None)
    if not isinstance(signature, dict):
        return None

    template_by_name = dict(zip(bound.keys(), template))

    gx = int(grid[0])
    gy = int(grid[1]) if len(grid) > 1 else 1
    gz = int(grid[2]) if len(grid) > 2 else 1
    if gx <= 0 or gy <= 0 or gz <= 0:
        return None

    is_musa = (
        getattr(meta, "backend_name", None) == "musa"
        or getattr(getattr(meta, "target", None), "backend", None) == "musa"
    )
    warp_size = int(
        getattr(meta, "warp_size", None)
        or getattr(getattr(meta, "target", None), "warp_size", 32)
    )
    bx = int(meta.num_warps) * warp_size
    smem = int(getattr(meta, "shared", 0))

    nargs = len(args)
    if nargs > _MAX_CALL_ARGS:
        return None

    # Compute alignment requirements per call arg from Triton attrs.
    attrs = getattr(src, "attrs", {}) or {}
    constants = getattr(src, "constants", None) or {}
    param_order = {name: i for i, name in enumerate(bound.keys())}
    div16_indices = (
        set(attrs.arg_properties.get("tt.divisibility", ()))
        if hasattr(attrs, "arg_properties")
        else None
    )
    call_align = [1] * nargs
    kparam_specs: list[tuple[int, int, int]] = []

    for param_idx, (param_name, sig_type) in enumerate(signature.items()):
        if sig_type == "constexpr" or param_name in constants:
            continue
        if isinstance(sig_type, str) and (
            sig_type.startswith("tensordesc")
            or sig_type in {"nvTmaDesc", "mtTmaDesc"}
        ):
            return None
        if param_name not in template_by_name or param_name not in bound:
            return None
        src_item = template_by_name[param_name]
        bound_val = bound[param_name]

        if isinstance(sig_type, str) and sig_type.startswith("*"):
            if isinstance(src_item, call_ref_cls):
                if src_item.kind != "positional":
                    return None
                arg_idx = int(src_item.key)
                if args[arg_idx] is None:
                    kparam_specs.append((_SRC_LITERAL, -1, 0))
                elif isinstance(args[arg_idx], torch.Tensor):
                    if isinstance(attrs, dict):
                        param_attrs = attrs.get((param_idx,), ())
                        for attr in param_attrs:
                            if isinstance(attr, (list, tuple)) and len(attr) == 2:
                                if attr[0] == "tt.divisibility":
                                    d = int(attr[1])
                                    if d > call_align[arg_idx] and (d & (d - 1)) == 0:
                                        call_align[arg_idx] = d
                    elif div16_indices is not None:
                        if param_order.get(param_name) in div16_indices:
                            call_align[arg_idx] = max(call_align[arg_idx], 16)
                    kparam_specs.append(
                        (_SRC_TENSOR_PTR, arg_idx, int(bound_val.data_ptr()))
                    )
                else:
                    return None
            elif isinstance(src_item, literal_cls) and src_item.value is None:
                kparam_specs.append((_SRC_LITERAL, -1, 0))
            else:
                return None
        else:
            pack_ty = str(sig_type)
            if is_musa and pack_ty in {"fp16", "bf16", "f32"}:
                # mtgpu/driver.py ty_to_cpp passes fp16/bf16 scalars as 32-bit float.
                pack_ty = "fp32"
            packed = _pack_scalar_u64(pack_ty, bound_val)
            if packed is None:
                return None
            kparam_specs.append((_SRC_LITERAL, -1, packed))

    if not is_musa:
        # Trailing hidden scratch pointers required by Triton's CUDA/Iluvatar kernel ABI.
        kparam_specs.append((_SRC_LITERAL, -1, 0))
        kparam_specs.append((_SRC_LITERAL, -1, 0))

    if len(kparam_specs) > _MAX_KPARAMS:
        return None

    # Determine output positions and alias expectations.
    public_args = tuple(abi.public_args)
    output_set = set(abi.outputs)
    output_indices = [
        idx for idx, name in enumerate(public_args)
        if name in output_set and idx < nargs
    ]
    first_output_index = output_indices[0] if output_indices else -1

    spans = [
        tensor_memory_span(arg) if isinstance(arg, torch.Tensor) else None
        for arg in args
    ]

    call_specs = []
    for i, arg in enumerate(args):
        is_out = 1 if i in output_indices else 0
        aliased_mask = 0
        if isinstance(arg, torch.Tensor):
            if arg.device.type != ("musa" if is_musa else "cuda") or arg.device.index != device:
                return None
            if arg.dim() < 1 or arg.dim() > _MAX_NDIM or arg.numel() == 0:
                return None
            span = spans[i]
            if span is None or span[1] is None or span[2] is None:
                return None
            base_ptr = int(arg.data_ptr())
            span_lo = int(span[1]) - base_ptr
            span_hi = int(span[2]) - base_ptr
            if is_out:
                for j, other in enumerate(args):
                    if j == i or not isinstance(other, torch.Tensor):
                        continue
                    if memory_spans_overlap(span, spans[j]):
                        if int(other.data_ptr()) != base_ptr:
                            # Partial overlap alias: leave to Python path.
                            return None
                        aliased_mask |= 1 << j
            call_specs.append(
                (
                    _ARG_TENSOR,
                    arg,
                    call_align[i] - 1,
                    span_lo,
                    span_hi,
                    is_out,
                    aliased_mask,
                )
            )
        elif type(arg) is bool:
            call_specs.append((_ARG_BOOL, 1 if arg else 0, 0, 0, 0, 0, 0))
        elif type(arg) is int:
            call_specs.append((_ARG_INT, arg, 0, 0, 0, 0, 0))
        elif type(arg) is float:
            call_specs.append((_ARG_FLOAT, arg, 0, 0, 0, 0, 0))
        elif arg is None:
            call_specs.append((_ARG_NONE, None, 0, 0, 0, 0, 0))
        else:
            return None

    use_graph = 0 if os.environ.get("NINETOOTHED_TRITON_FAST_GRAPH", "1") == "0" else 1

    return ext.make_fast_plan(
        compiled,
        int(device),
        gx,
        gy,
        gz,
        bx,
        1,
        1,
        smem,
        int(compiled.function),
        first_output_index,
        use_graph,
        tuple(call_specs),
        tuple(kparam_specs),
    )
