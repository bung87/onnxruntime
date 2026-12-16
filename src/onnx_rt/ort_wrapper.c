/* ort_wrapper.c - ONNX Runtime C API wrapper */
#if defined(__has_include)
#  if __has_include(<onnxruntime/onnxruntime_c_api.h>)
#    include <onnxruntime/onnxruntime_c_api.h>
#  else
#    include <onnxruntime_c_api.h>
#  endif
#else
#  include <onnxruntime/onnxruntime_c_api.h>
#endif

/* Override header's ORT_API_VERSION with Nim's value (passed via -DORT_API_VERSION_WANTED=N) */
#ifdef ORT_API_VERSION_WANTED
#undef ORT_API_VERSION
#define ORT_API_VERSION ORT_API_VERSION_WANTED
#endif

#include <stdlib.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#endif

static const OrtApi* g_ort = NULL;

static int ort_init(void) {
    if (!g_ort) {
        const OrtApiBase* base = OrtGetApiBase();
        if (!base) return -1;
        g_ort = base->GetApi(ORT_API_VERSION);
    }
    return g_ort ? 0 : -1;
}

/* Status */
const char* ort_GetErrorMessage(OrtStatus* status) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetErrorMessage(status);
}

void ort_ReleaseStatus(OrtStatus* status) {
    if (ort_init() != 0) return;
    g_ort->ReleaseStatus(status);
}

/* Environment */
OrtStatus* ort_CreateEnv(OrtLoggingLevel log_severity_level, const char* logid, OrtEnv** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->CreateEnv(log_severity_level, logid, out);
}

void ort_ReleaseEnv(OrtEnv* env) {
    if (ort_init() != 0 || !env) return;
    g_ort->ReleaseEnv(env);
}

/* Session */
OrtStatus* ort_CreateSession(OrtEnv* env, const char* model_path, OrtSessionOptions* options, OrtSession** out) {
    if (ort_init() != 0) return NULL;
#ifdef _WIN32
    /* On Windows, ORT expects wchar_t* (ORTCHAR_T). Convert UTF-8 to UTF-16. */
    int wlen = MultiByteToWideChar(CP_UTF8, 0, model_path, -1, NULL, 0);
    if (wlen <= 0) {
        return g_ort->CreateSession(env, model_path, options, out);
    }
    wchar_t* wpath = (wchar_t*)malloc(wlen * sizeof(wchar_t));
    if (!wpath) {
        return g_ort->CreateSession(env, model_path, options, out);
    }
    MultiByteToWideChar(CP_UTF8, 0, model_path, -1, wpath, wlen);
    OrtStatus* status = g_ort->CreateSession(env, wpath, options, out);
    free(wpath);
    return status;
#else
    return g_ort->CreateSession(env, model_path, options, out);
#endif
}

void ort_ReleaseSession(OrtSession* session) {
    if (ort_init() != 0 || !session) return;
    g_ort->ReleaseSession(session);
}

OrtStatus* ort_CreateSessionFromArray(OrtEnv* env, const void* model_data, size_t model_data_length,
                                      OrtSessionOptions* options, OrtSession** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->CreateSessionFromArray(env, model_data, model_data_length, options, out);
}

OrtStatus* ort_Run(OrtSession* session, OrtRunOptions* run_options,
                   const char* const* input_names, const OrtValue* const* inputs, size_t input_len,
                   const char* const* output_names, size_t output_names_len, OrtValue** outputs) {
    if (ort_init() != 0) return NULL;
    return g_ort->Run(session, run_options, input_names, inputs, input_len, 
                      output_names, output_names_len, outputs);
}

/* RunOptions */
OrtStatus* ort_CreateRunOptions(OrtRunOptions** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->CreateRunOptions(out);
}

void ort_ReleaseRunOptions(OrtRunOptions* options) {
    if (ort_init() != 0 || !options) return;
    g_ort->ReleaseRunOptions(options);
}

OrtStatus* ort_RunOptionsSetRunLogVerbosityLevel(OrtRunOptions* options, int log_verbosity_level) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsSetRunLogVerbosityLevel(options, log_verbosity_level);
}

OrtStatus* ort_RunOptionsSetRunLogSeverityLevel(OrtRunOptions* options, int log_severity_level) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsSetRunLogSeverityLevel(options, log_severity_level);
}

OrtStatus* ort_RunOptionsSetRunTag(OrtRunOptions* options, const char* run_tag) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsSetRunTag(options, run_tag);
}

OrtStatus* ort_RunOptionsGetRunLogVerbosityLevel(OrtRunOptions* options, int* log_verbosity_level) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsGetRunLogVerbosityLevel(options, log_verbosity_level);
}

OrtStatus* ort_RunOptionsGetRunLogSeverityLevel(OrtRunOptions* options, int* log_severity_level) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsGetRunLogSeverityLevel(options, log_severity_level);
}

OrtStatus* ort_RunOptionsGetRunTag(OrtRunOptions* options, const char** run_tag) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsGetRunTag(options, run_tag);
}

OrtStatus* ort_RunOptionsSetTerminate(OrtRunOptions* options) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsSetTerminate(options);
}

OrtStatus* ort_RunOptionsUnsetTerminate(OrtRunOptions* options) {
    if (ort_init() != 0) return NULL;
    return g_ort->RunOptionsUnsetTerminate(options);
}

OrtStatus* ort_AddRunConfigEntry(OrtRunOptions* options, const char* config_key, const char* config_value) {
    if (ort_init() != 0) return NULL;
    return g_ort->AddRunConfigEntry(options, config_key, config_value);
}

/* SessionOptions */
OrtStatus* ort_CreateSessionOptions(OrtSessionOptions** options) {
    if (ort_init() != 0) return NULL;
    return g_ort->CreateSessionOptions(options);
}

void ort_ReleaseSessionOptions(OrtSessionOptions* options) {
    if (ort_init() != 0 || !options) return;
    g_ort->ReleaseSessionOptions(options);
}

OrtStatus* ort_CloneSessionOptions(OrtSessionOptions* in_options, OrtSessionOptions** out_options) {
    if (ort_init() != 0) return NULL;
    return g_ort->CloneSessionOptions(in_options, out_options);
}

OrtStatus* ort_EnableCpuMemArena(OrtSessionOptions* options) {
    if (ort_init() != 0) return NULL;
    return g_ort->EnableCpuMemArena(options);
}

OrtStatus* ort_SetIntraOpNumThreads(OrtSessionOptions* options, int num_threads) {
    if (ort_init() != 0) return NULL;
    return g_ort->SetIntraOpNumThreads(options, num_threads);
}

OrtStatus* ort_SetInterOpNumThreads(OrtSessionOptions* options, int num_threads) {
    if (ort_init() != 0) return NULL;
    return g_ort->SetInterOpNumThreads(options, num_threads);
}

OrtStatus* ort_AddSessionConfigEntry(OrtSessionOptions* options, const char* key, const char* value) {
    if (ort_init() != 0) return NULL;
    return g_ort->AddSessionConfigEntry(options, key, value);
}

OrtStatus* ort_SessionOptionsAppendExecutionProvider_CUDA(OrtSessionOptions* options, int device_id) {
    if (ort_init() != 0) return NULL;
    /* Use generic AppendExecutionProvider for maximum compatibility.
     * The named provider functions are available since ORT 1.9. */
    const char* keys[] = {"device_id"};
    const char* vals[] = {"0"};
    char buf[16];
    snprintf(buf, sizeof(buf), "%d", device_id);
    vals[0] = buf;
    return g_ort->SessionOptionsAppendExecutionProvider(options, "CUDAExecutionProvider", keys, vals, 1);
}

OrtStatus* ort_SessionOptionsAppendExecutionProvider_Dml(OrtSessionOptions* options, int device_id) {
    if (ort_init() != 0) return NULL;
    const char* keys[] = {"device_id"};
    char buf[16];
    snprintf(buf, sizeof(buf), "%d", device_id);
    const char* vals[] = {buf};
    return g_ort->SessionOptionsAppendExecutionProvider(options, "DmlExecutionProvider", keys, vals, 1);
}

OrtStatus* ort_SessionOptionsAppendExecutionProvider_Rocm(OrtSessionOptions* options, int device_id) {
    if (ort_init() != 0) return NULL;
    const char* keys[] = {"device_id"};
    char buf[16];
    snprintf(buf, sizeof(buf), "%d", device_id);
    const char* vals[] = {buf};
    return g_ort->SessionOptionsAppendExecutionProvider(options, "ROCMExecutionProvider", keys, vals, 1);
}

OrtStatus* ort_SessionOptionsAppendExecutionProvider_CoreML(OrtSessionOptions* options) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionOptionsAppendExecutionProvider(options, "CoreMLExecutionProvider", NULL, NULL, 0);
}

OrtStatus* ort_AppendExecutionProviderByName(OrtSessionOptions* options, const char* provider_name) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionOptionsAppendExecutionProvider(options, provider_name, NULL, NULL, 0);
}

/* Providers actually compiled into the loaded onnxruntime build. */
OrtStatus* ort_GetAvailableProviders(char*** out_ptr, int* length_ptr) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetAvailableProviders(out_ptr, length_ptr);
}

OrtStatus* ort_ReleaseAvailableProviders(char** ptr, int providers_len) {
    if (ort_init() != 0) return NULL;
    return g_ort->ReleaseAvailableProviders(ptr, providers_len);
}

/* Graph optimization */
OrtStatus* ort_SetGraphOptimizationLevel(OrtSessionOptions* options, int level) {
    if (ort_init() != 0) return NULL;
    return g_ort->SetSessionGraphOptimizationLevel(options, (GraphOptimizationLevel)level);
}

OrtStatus* ort_SetExecutionMode(OrtSessionOptions* options, int mode) {
    if (ort_init() != 0) return NULL;
    return g_ort->SetSessionExecutionMode(options, (ExecutionMode)mode);
}

OrtStatus* ort_SetOptimizedModelFilePath(OrtSessionOptions* options, const char* path) {
    if (ort_init() != 0) return NULL;
#ifdef _WIN32
    /* ORTCHAR_T is wchar_t on Windows; convert UTF-8 to UTF-16. */
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
    if (wlen <= 0) {
        return g_ort->SetOptimizedModelFilePath(options, (const ORTCHAR_T*)path);
    }
    wchar_t* wpath = (wchar_t*)malloc(wlen * sizeof(wchar_t));
    if (!wpath) {
        return g_ort->SetOptimizedModelFilePath(options, (const ORTCHAR_T*)path);
    }
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen);
    OrtStatus* status = g_ort->SetOptimizedModelFilePath(options, wpath);
    free(wpath);
    return status;
#else
    return g_ort->SetOptimizedModelFilePath(options, path);
#endif
}

/* MemoryInfo */
OrtStatus* ort_CreateCpuMemoryInfo(OrtAllocatorType type, OrtMemType mem_type, OrtMemoryInfo** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->CreateCpuMemoryInfo(type, mem_type, out);
}

void ort_ReleaseMemoryInfo(OrtMemoryInfo* info) {
    if (ort_init() != 0 || !info) return;
    g_ort->ReleaseMemoryInfo(info);
}

/* Allocator */
OrtStatus* ort_GetAllocatorWithDefaultOptions(OrtAllocator** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetAllocatorWithDefaultOptions(out);
}

void ort_ReleaseAllocator(OrtAllocator* allocator) {
    if (ort_init() != 0 || !allocator) return;
    g_ort->ReleaseAllocator(allocator);
}

/* Tensor */
OrtStatus* ort_CreateTensorWithDataAsOrtValue(OrtMemoryInfo* info, void* p_data, size_t p_data_len,
                                               int64_t* shape, size_t shape_len,
                                               ONNXTensorElementDataType type, OrtValue** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->CreateTensorWithDataAsOrtValue(info, p_data, p_data_len, shape, shape_len, type, out);
}

void ort_ReleaseValue(OrtValue* value) {
    if (ort_init() != 0 || !value) return;
    g_ort->ReleaseValue(value);
}

OrtStatus* ort_GetTensorMutableData(OrtValue* value, void** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetTensorMutableData(value, out);
}

OrtStatus* ort_GetTensorTypeAndShape(OrtValue* value, OrtTensorTypeAndShapeInfo** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetTensorTypeAndShape(value, out);
}

/* TypeInfo */
OrtStatus* ort_GetTypeInfo(OrtValue* value, OrtTypeInfo** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetTypeInfo(value, out);
}

void ort_ReleaseTypeInfo(OrtTypeInfo* type_info) {
    if (ort_init() != 0 || !type_info) return;
    g_ort->ReleaseTypeInfo(type_info);
}

OrtStatus* ort_CastTypeInfoToTensorInfo(OrtTypeInfo* type_info, const OrtTensorTypeAndShapeInfo** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->CastTypeInfoToTensorInfo(type_info, out);
}

void ort_ReleaseTensorTypeAndShapeInfo(OrtTensorTypeAndShapeInfo* info) {
    if (ort_init() != 0 || !info) return;
    g_ort->ReleaseTensorTypeAndShapeInfo(info);
}

OrtStatus* ort_GetDimensionsCount(OrtTensorTypeAndShapeInfo* info, size_t* out) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetDimensionsCount(info, out);
}

OrtStatus* ort_GetDimensions(OrtTensorTypeAndShapeInfo* info, int64_t* dim_values, size_t dim_values_length) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetDimensions(info, dim_values, dim_values_length);
}

OrtStatus* ort_GetTensorShapeElementCount(OrtTensorTypeAndShapeInfo* info, size_t* out) {
    if (ort_init() != 0) return NULL;
    return g_ort->GetTensorShapeElementCount(info, out);
}

/* Session introspection */
OrtStatus* ort_SessionGetInputCount(OrtSession* session, size_t* out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetInputCount(session, out);
}

OrtStatus* ort_SessionGetOutputCount(OrtSession* session, size_t* out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetOutputCount(session, out);
}

OrtStatus* ort_SessionGetInputName(OrtSession* session, size_t index, OrtAllocator* allocator, char** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetInputName(session, index, allocator, out);
}

OrtStatus* ort_SessionGetOutputName(OrtSession* session, size_t index, OrtAllocator* allocator, char** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetOutputName(session, index, allocator, out);
}

OrtStatus* ort_SessionGetInputTypeInfo(OrtSession* session, size_t index, OrtTypeInfo** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetInputTypeInfo(session, index, out);
}

OrtStatus* ort_SessionGetOutputTypeInfo(OrtSession* session, size_t index, OrtTypeInfo** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetOutputTypeInfo(session, index, out);
}

/* Model Metadata */
OrtStatus* ort_SessionGetModelMetadata(OrtSession* session, OrtModelMetadata** out) {
    if (ort_init() != 0) return NULL;
    return g_ort->SessionGetModelMetadata(session, out);
}

void ort_ReleaseModelMetadata(OrtModelMetadata* metadata) {
    if (ort_init() != 0 || !metadata) return;
    g_ort->ReleaseModelMetadata(metadata);
}

OrtStatus* ort_ModelMetadataGetProducerName(OrtModelMetadata* metadata, OrtAllocator* allocator, char** value) {
    if (ort_init() != 0) return NULL;
    return g_ort->ModelMetadataGetProducerName(metadata, allocator, value);
}

OrtStatus* ort_ModelMetadataGetGraphName(OrtModelMetadata* metadata, OrtAllocator* allocator, char** value) {
    if (ort_init() != 0) return NULL;
    return g_ort->ModelMetadataGetGraphName(metadata, allocator, value);
}

OrtStatus* ort_ModelMetadataGetDomain(OrtModelMetadata* metadata, OrtAllocator* allocator, char** value) {
    if (ort_init() != 0) return NULL;
    return g_ort->ModelMetadataGetDomain(metadata, allocator, value);
}

OrtStatus* ort_ModelMetadataGetDescription(OrtModelMetadata* metadata, OrtAllocator* allocator, char** value) {
    if (ort_init() != 0) return NULL;
    return g_ort->ModelMetadataGetDescription(metadata, allocator, value);
}

OrtStatus* ort_ModelMetadataGetVersion(OrtModelMetadata* metadata, int64_t* value) {
    if (ort_init() != 0) return NULL;
    return g_ort->ModelMetadataGetVersion(metadata, value);
}

OrtStatus* ort_ModelMetadataLookupCustomMetadataMap(OrtModelMetadata* metadata, OrtAllocator* allocator,
                                                     const char* key, char** value) {
    if (ort_init() != 0) return NULL;
    return g_ort->ModelMetadataLookupCustomMetadataMap(metadata, allocator, key, value);
}
