## ort_bindings.nim
## Low-level Nim bindings for ONNX Runtime C API
##
## Path configuration:
##   -d:ortPath=PATH      - Set ONNX Runtime installation path (auto-adds include/ and lib/)
##
## Examples:
##   nim c your_app.nim                              # Use system default paths
##   nim c -d:ortPath=/opt/onnxruntime your_app.nim  # Use custom installation path

const
  OrtApiVersion* {.intdefine.} = 24

# Pass API version to C wrapper (use separate macro name to avoid header conflicts)
{.passC: "-DORT_API_VERSION_WANTED=" & $OrtApiVersion.}

const
  # Platform-specific library names
  OrtLibName* = when defined(macosx): "libonnxruntime.dylib"
                elif defined(windows): "onnxruntime.dll"
                else: "libonnxruntime.so"

  # Optional ONNX Runtime installation path
  OrtPath {.strdefine.} = ""


when OrtPath != "":
  import std/os
  const base = OrtPath
  const inc = base / "include"
  const lib = base / "lib"

  {.passC: "-I" & inc.}
  {.passL: "-L" & lib.}

else:
  when defined(macosx):
    import std/os
    const prefix = gorge("brew --prefix onnxruntime")
    const inc = prefix / "include"
    const lib = prefix / "lib"

    {.passC: "-I" & inc.}
    {.passL: "-L" & lib.}
    {.passL: "-Wl,-rpath," & lib.}

{.passL: "-lonnxruntime".}

{.compile: "ort_wrapper.c".}
# SAL annotations are MSVC-only; define them as empty on other compilers
when not defined(vcc):
  {.passC: "-D_In_=\"\" -D_In_z_=\"\" -D_Out_opt_=\"\" -D_Outptr_opt_=\"\" -D_Ret_maybenull_=\"\" -D_Check_return_=\"\" -D_Success_(x)=\"\" -D_Function_class_(x)=\"\" -D_Ret_z_=\"\" -D_Ret_notnull_=\"\" -D_Ret_writes_maybenull_(x)=\"\" -D_Ret_writes_(x)=\"\" -D_Ret_range_(x,y)=\"\" -D_In_range_(x,y)=\"\" -D_Field_size_(x)=\"\" -D_Field_size_opt_(x)=\"\" -D_Frees_ptr_opt_=\"\" -D_Return_type_success_(x)=\"\"".}


{.push, header: "<onnxruntime/onnxruntime_c_api.h>", cdecl.}

type
  ONNXTensorElementDataType* {.size: sizeof(cint).} = enum
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
    ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
    ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64
    ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64
    ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4

  OrtLoggingLevel* {.size: sizeof(cint).} = enum
    ORT_LOGGING_LEVEL_VERBOSE
    ORT_LOGGING_LEVEL_INFO
    ORT_LOGGING_LEVEL_WARNING
    ORT_LOGGING_LEVEL_ERROR
    ORT_LOGGING_LEVEL_FATAL

  OrtErrorCode* {.size: sizeof(cint).} = enum
    ORT_OK
    ORT_FAIL
    ORT_INVALID_ARGUMENT
    ORT_NO_SUCHFILE
    ORT_NO_MODEL
    ORT_ENGINE_ERROR
    ORT_RUNTIME_EXCEPTION
    ORT_INVALID_PROTOBUF
    ORT_MODEL_LOADED
    ORT_NOT_IMPLEMENTED
    ORT_INVALID_GRAPH
    ORT_EP_FAIL

  GraphOptimizationLevel* {.size: sizeof(cint).} = enum
    ORT_DISABLE_ALL = 0
    ORT_ENABLE_BASIC = 1
    ORT_ENABLE_EXTENDED = 2
    ORT_ENABLE_ALL = 99

  ExecutionMode* {.size: sizeof(cint).} = enum
    ORT_SEQUENTIAL = 0
    ORT_PARALLEL = 1

  OrtAllocatorType* {.size: sizeof(cint).} = enum
    OrtInvalidAllocator = -1
    OrtDeviceAllocator = 0
    OrtArenaAllocator = 1

  OrtMemType* {.size: sizeof(cint).} = enum
    OrtMemTypeCPUInput = -2
    OrtMemTypeCPUOutput = -1
    OrtMemTypeDefault = 0

  # Opaque handle types
  OrtEnvObj = object
  OrtEnv* = ptr OrtEnvObj

  OrtStatusObj = object
  OrtStatus* = ptr OrtStatusObj
  OrtStatusPtr* = OrtStatus

  OrtMemoryInfoObj = object
  OrtMemoryInfo* = ptr OrtMemoryInfoObj

  OrtSessionObj = object
  OrtSession* = ptr OrtSessionObj

  OrtValueObj = object
  OrtValue* = ptr OrtValueObj

  OrtRunOptionsObj = object
  OrtRunOptions* = ptr OrtRunOptionsObj

  OrtTypeInfoObj = object
  OrtTypeInfo* = ptr OrtTypeInfoObj

  OrtTensorTypeAndShapeInfoObj = object
  OrtTensorTypeAndShapeInfo* = ptr OrtTensorTypeAndShapeInfoObj

  OrtSessionOptionsObj = object
  OrtSessionOptions* = ptr OrtSessionOptionsObj

  OrtAllocatorObj = object
  OrtAllocator* = ptr OrtAllocatorObj

  OrtModelMetadataObj = object
  OrtModelMetadata* = ptr OrtModelMetadataObj

{.pop.}


proc GetErrorMessage*(status: OrtStatusPtr): cstring {.importc: "ort_GetErrorMessage", cdecl.}
proc ReleaseStatus*(status: OrtStatusPtr) {.importc: "ort_ReleaseStatus", cdecl.}

proc CreateEnv*(log_severity_level: OrtLoggingLevel, logid: cstring, outs: ptr OrtEnv): OrtStatusPtr {.importc: "ort_CreateEnv", cdecl.}
proc ReleaseEnv*(env: OrtEnv) {.importc: "ort_ReleaseEnv", cdecl.}

proc CreateSession*(env: OrtEnv, model_path: cstring, options: OrtSessionOptions, outs: ptr OrtSession): OrtStatusPtr {.importc: "ort_CreateSession", cdecl.}
proc CreateSessionFromArray*(env: OrtEnv, model_data: pointer, model_data_length: csize_t, options: OrtSessionOptions, outs: ptr OrtSession): OrtStatusPtr {.importc: "ort_CreateSessionFromArray", cdecl.}
proc ReleaseSession*(session: OrtSession) {.importc: "ort_ReleaseSession", cdecl.}
proc Run*(session: OrtSession, run_options: OrtRunOptions, input_names: ptr cstring, inputs: ptr OrtValue, input_len: csize_t, output_names: ptr cstring, output_names_len: csize_t, outputs: ptr OrtValue): OrtStatusPtr {.importc: "ort_Run", cdecl.}

# RunOptions
proc CreateRunOptions*(outs: ptr OrtRunOptions): OrtStatusPtr {.importc: "ort_CreateRunOptions", cdecl.}
proc ReleaseRunOptions*(options: OrtRunOptions) {.importc: "ort_ReleaseRunOptions", cdecl.}
proc RunOptionsSetRunLogVerbosityLevel*(options: OrtRunOptions, log_verbosity_level: cint): OrtStatusPtr {.importc: "ort_RunOptionsSetRunLogVerbosityLevel", cdecl.}
proc RunOptionsSetRunLogSeverityLevel*(options: OrtRunOptions, log_severity_level: cint): OrtStatusPtr {.importc: "ort_RunOptionsSetRunLogSeverityLevel", cdecl.}
proc RunOptionsSetRunTag*(options: OrtRunOptions, run_tag: cstring): OrtStatusPtr {.importc: "ort_RunOptionsSetRunTag", cdecl.}
proc RunOptionsGetRunLogVerbosityLevel*(options: OrtRunOptions, log_verbosity_level: ptr cint): OrtStatusPtr {.importc: "ort_RunOptionsGetRunLogVerbosityLevel", cdecl.}
proc RunOptionsGetRunLogSeverityLevel*(options: OrtRunOptions, log_severity_level: ptr cint): OrtStatusPtr {.importc: "ort_RunOptionsGetRunLogSeverityLevel", cdecl.}
proc RunOptionsGetRunTag*(options: OrtRunOptions, run_tag: ptr cstring): OrtStatusPtr {.importc: "ort_RunOptionsGetRunTag", cdecl.}
proc RunOptionsSetTerminate*(options: OrtRunOptions): OrtStatusPtr {.importc: "ort_RunOptionsSetTerminate", cdecl.}
proc RunOptionsUnsetTerminate*(options: OrtRunOptions): OrtStatusPtr {.importc: "ort_RunOptionsUnsetTerminate", cdecl.}
proc AddRunConfigEntry*(options: OrtRunOptions, config_key, config_value: cstring): OrtStatusPtr {.importc: "ort_AddRunConfigEntry", cdecl.}

# SessionOptions
proc CreateSessionOptions*(options: ptr OrtSessionOptions): OrtStatusPtr {.importc: "ort_CreateSessionOptions", cdecl.}
proc ReleaseSessionOptions*(options: OrtSessionOptions) {.importc: "ort_ReleaseSessionOptions", cdecl.}
proc CloneSessionOptions*(in_options: OrtSessionOptions, out_options: ptr OrtSessionOptions): OrtStatusPtr {.importc: "ort_CloneSessionOptions", cdecl.}
proc EnableCpuMemArena*(options: OrtSessionOptions): OrtStatusPtr {.importc: "ort_EnableCpuMemArena", cdecl.}
proc SetIntraOpNumThreads*(options: OrtSessionOptions, numThreads: cint): OrtStatusPtr {.importc: "ort_SetIntraOpNumThreads", cdecl.}
proc SetInterOpNumThreads*(options: OrtSessionOptions, numThreads: cint): OrtStatusPtr {.importc: "ort_SetInterOpNumThreads", cdecl.}
proc AddSessionConfigEntry*(options: OrtSessionOptions, key, value: cstring): OrtStatusPtr {.importc: "ort_AddSessionConfigEntry", cdecl.}
proc SessionOptionsAppendExecutionProvider_CUDA*(options: OrtSessionOptions, device_id: cint): OrtStatusPtr {.importc: "ort_SessionOptionsAppendExecutionProvider_CUDA", cdecl.}
proc SessionOptionsAppendExecutionProvider_Dml*(options: OrtSessionOptions, device_id: cint): OrtStatusPtr {.importc: "ort_SessionOptionsAppendExecutionProvider_Dml", cdecl.}
proc SessionOptionsAppendExecutionProvider_Rocm*(options: OrtSessionOptions, device_id: cint): OrtStatusPtr {.importc: "ort_SessionOptionsAppendExecutionProvider_Rocm", cdecl.}
proc SessionOptionsAppendExecutionProvider_CoreML*(options: OrtSessionOptions): OrtStatusPtr {.importc: "ort_SessionOptionsAppendExecutionProvider_CoreML", cdecl.}
proc AppendExecutionProviderByName*(options: OrtSessionOptions, provider_name: cstring): OrtStatusPtr {.importc: "ort_AppendExecutionProviderByName", cdecl.}
proc GetAvailableProviders*(out_ptr: ptr ptr cstring, length_ptr: ptr cint): OrtStatusPtr {.importc: "ort_GetAvailableProviders", cdecl.}
proc ReleaseAvailableProviders*(p: ptr cstring, providers_len: cint): OrtStatusPtr {.importc: "ort_ReleaseAvailableProviders", cdecl.}
proc SetGraphOptimizationLevel*(options: OrtSessionOptions, level: GraphOptimizationLevel): OrtStatusPtr {.importc: "ort_SetGraphOptimizationLevel", cdecl.}
proc SetExecutionMode*(options: OrtSessionOptions, mode: ExecutionMode): OrtStatusPtr {.importc: "ort_SetExecutionMode", cdecl.}
proc SetOptimizedModelFilePath*(options: OrtSessionOptions, path: cstring): OrtStatusPtr {.importc: "ort_SetOptimizedModelFilePath", cdecl.}

proc CreateCpuMemoryInfo*(`type`: OrtAllocatorType, mem_type: OrtMemType, outs: ptr OrtMemoryInfo): OrtStatusPtr {.importc: "ort_CreateCpuMemoryInfo", cdecl.}
proc ReleaseMemoryInfo*(info: OrtMemoryInfo) {.importc: "ort_ReleaseMemoryInfo", cdecl.}

proc GetAllocatorWithDefaultOptions*(outs: ptr OrtAllocator): OrtStatusPtr {.importc: "ort_GetAllocatorWithDefaultOptions", cdecl.}
proc ReleaseAllocator*(allocator: OrtAllocator) {.importc: "ort_ReleaseAllocator", cdecl.}

proc CreateTensorWithDataAsOrtValue*(info: OrtMemoryInfo, p_data: pointer, p_data_len: csize_t, shape: ptr int64, shape_len: csize_t, `type`: ONNXTensorElementDataType, outs: ptr OrtValue): OrtStatusPtr {.importc: "ort_CreateTensorWithDataAsOrtValue", cdecl.}
proc ReleaseValue*(value: OrtValue) {.importc: "ort_ReleaseValue", cdecl.}
proc GetTensorMutableData*(value: OrtValue, outs: ptr pointer): OrtStatusPtr {.importc: "ort_GetTensorMutableData", cdecl.}
proc GetTensorTypeAndShape*(value: OrtValue, outs: ptr OrtTensorTypeAndShapeInfo): OrtStatusPtr {.importc: "ort_GetTensorTypeAndShape", cdecl.}

proc GetTypeInfo*(value: OrtValue, outs: ptr OrtTypeInfo): OrtStatusPtr {.importc: "ort_GetTypeInfo", cdecl.}
proc ReleaseTypeInfo*(type_info: OrtTypeInfo) {.importc: "ort_ReleaseTypeInfo", cdecl.}
proc CastTypeInfoToTensorInfo*(type_info: OrtTypeInfo, outs: ptr OrtTensorTypeAndShapeInfo): OrtStatusPtr {.importc: "ort_CastTypeInfoToTensorInfo", cdecl.}
proc ReleaseTensorTypeAndShapeInfo*(info: OrtTensorTypeAndShapeInfo) {.importc: "ort_ReleaseTensorTypeAndShapeInfo", cdecl.}
proc GetDimensionsCount*(info: OrtTensorTypeAndShapeInfo, outs: ptr csize_t): OrtStatusPtr {.importc: "ort_GetDimensionsCount", cdecl.}
proc GetDimensions*(info: OrtTensorTypeAndShapeInfo, dim_values: ptr int64, dim_values_length: csize_t): OrtStatusPtr {.importc: "ort_GetDimensions", cdecl.}
proc GetTensorShapeElementCount*(info: OrtTensorTypeAndShapeInfo, outs: ptr csize_t): OrtStatusPtr {.importc: "ort_GetTensorShapeElementCount", cdecl.}

proc SessionGetInputCount*(session: OrtSession, outs: ptr csize_t): OrtStatusPtr {.importc: "ort_SessionGetInputCount", cdecl.}
proc SessionGetOutputCount*(session: OrtSession, outs: ptr csize_t): OrtStatusPtr {.importc: "ort_SessionGetOutputCount", cdecl.}
proc SessionGetInputName*(session: OrtSession, index: csize_t, allocator: OrtAllocator, outs: ptr cstring): OrtStatusPtr {.importc: "ort_SessionGetInputName", cdecl.}
proc SessionGetOutputName*(session: OrtSession, index: csize_t, allocator: OrtAllocator, outs: ptr cstring): OrtStatusPtr {.importc: "ort_SessionGetOutputName", cdecl.}
proc SessionGetInputTypeInfo*(session: OrtSession, index: csize_t, outs: ptr OrtTypeInfo): OrtStatusPtr {.importc: "ort_SessionGetInputTypeInfo", cdecl.}
proc SessionGetOutputTypeInfo*(session: OrtSession, index: csize_t, outs: ptr OrtTypeInfo): OrtStatusPtr {.importc: "ort_SessionGetOutputTypeInfo", cdecl.}

# Model Metadata
proc SessionGetModelMetadata*(session: OrtSession, outs: ptr OrtModelMetadata): OrtStatusPtr {.importc: "ort_SessionGetModelMetadata", cdecl.}
proc ReleaseModelMetadata*(metadata: OrtModelMetadata) {.importc: "ort_ReleaseModelMetadata", cdecl.}
proc ModelMetadataGetProducerName*(metadata: OrtModelMetadata, allocator: OrtAllocator, value: ptr cstring): OrtStatusPtr {.importc: "ort_ModelMetadataGetProducerName", cdecl.}
proc ModelMetadataGetGraphName*(metadata: OrtModelMetadata, allocator: OrtAllocator, value: ptr cstring): OrtStatusPtr {.importc: "ort_ModelMetadataGetGraphName", cdecl.}
proc ModelMetadataGetDomain*(metadata: OrtModelMetadata, allocator: OrtAllocator, value: ptr cstring): OrtStatusPtr {.importc: "ort_ModelMetadataGetDomain", cdecl.}
proc ModelMetadataGetDescription*(metadata: OrtModelMetadata, allocator: OrtAllocator, value: ptr cstring): OrtStatusPtr {.importc: "ort_ModelMetadataGetDescription", cdecl.}
proc ModelMetadataGetVersion*(metadata: OrtModelMetadata, value: ptr int64): OrtStatusPtr {.importc: "ort_ModelMetadataGetVersion", cdecl.}
proc ModelMetadataLookupCustomMetadataMap*(metadata: OrtModelMetadata, allocator: OrtAllocator, key: cstring, value: ptr cstring): OrtStatusPtr {.importc: "ort_ModelMetadataLookupCustomMetadataMap", cdecl.}


proc checkStatus*(status: OrtStatusPtr) =
  ## Check status and raise exception on error
  if status != nil:
    let msg = $GetErrorMessage(status)
    ReleaseStatus(status)
    raise newException(CatchableError, msg)

proc `=destroy`*(info: OrtMemoryInfoObj) =
  let ptrInfo = cast[OrtMemoryInfo](addr info)
  if ptrInfo != nil:
    ReleaseMemoryInfo(ptrInfo)

proc `=destroy`*(value: OrtValueObj) =
  let ptrValue = cast[OrtValue](addr value)
  if ptrValue != nil:
    ReleaseValue(ptrValue)

proc `=destroy`*(session: OrtSessionObj) =
  let ptrSession = cast[OrtSession](addr session)
  if ptrSession != nil:
    ReleaseSession(ptrSession)

proc `=destroy`*(typeInfo: OrtTypeInfoObj) =
  let ptrTypeInfo = cast[OrtTypeInfo](addr typeInfo)
  if ptrTypeInfo != nil:
    ReleaseTypeInfo(ptrTypeInfo)

proc `=destroy`*(tensorInfo: OrtTensorTypeAndShapeInfoObj) =
  let ptrTensorInfo = cast[OrtTensorTypeAndShapeInfo](addr tensorInfo)
  if ptrTensorInfo != nil:
    ReleaseTensorTypeAndShapeInfo(ptrTensorInfo)

proc `=destroy`*(options: OrtSessionOptionsObj) =
  let ptrOptions = cast[OrtSessionOptions](addr options)
  if ptrOptions != nil:
    ReleaseSessionOptions(ptrOptions)

proc `=destroy`*(allocator: OrtAllocatorObj) =
  let ptrAllocator = cast[OrtAllocator](addr allocator)
  if ptrAllocator != nil:
    ReleaseAllocator(ptrAllocator)

proc `=destroy`*(metadata: OrtModelMetadataObj) =
  let ptrMetadata = cast[OrtModelMetadata](addr metadata)
  if ptrMetadata != nil:
    ReleaseModelMetadata(ptrMetadata)
