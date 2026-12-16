#if defined(__has_include)
#  if __has_include(<onnxruntime/onnxruntime_c_api.h>)
#    include <onnxruntime/onnxruntime_c_api.h>
#  else
#    include <onnxruntime_c_api.h>
#  endif
#else
#  include <onnxruntime/onnxruntime_c_api.h>
#endif
