## onnx_rt - High-level ONNX Runtime wrapper for Nim
##
## This module provides a high-level, user-friendly interface for loading and running
## ONNX models. All low-level error handling is managed internally - users don't need
## to call `checkStatus` manually.
##
## Example usage:
##
##   import onnx_rt
##
##   # Load the model
##   let model = loadModel("path/to/model.onnx")
##
##   # Create input tensor
##   let input = newInputTensor(@[1'i64, 2, 3, 4], shape = @[1'i64, 4])
##
##   # Run inference
##   let output = model.run(input)
##
##   echo output.shape   # [1, 4, vocab_size]
##   echo output.data    # Raw logits

import onnx_rt/[onnxmodel, ort_bindings]

# Re-export types that users need
export OnnxInputTensor, OnnxInputTensorFloat32, OnnxOutputTensor
export OnnxRuntimeError, OrtLoggingLevel, ONNXTensorElementDataType, OrtErrorCode

# Re-export low-level API for backward compatibility and advanced use
export OnnxModel, newOnnxModel, close, runInference, runInferenceFloat32
export runInferenceNeo, runInferenceNeoComplete, runInferenceNeoWithCache
export runInferenceMultiInput, NamedInputTensor
export getModelOutputNames, checkStatus, getSession, ReleaseValue


type
  Model* = ref object
    ## High-level wrapper for an ONNX model session.
    ## Provides a clean API for inference without manual error handling.
    internal*: OnnxModel

type
  InputTensor* = OnnxInputTensor
  InputTensorFloat32* = OnnxInputTensorFloat32
  OutputTensor* = OnnxOutputTensor

proc loadModel*(path: string, useCuda: bool = false, useDml: bool = false,
                useRocm: bool = false, useCoreML: bool = false,
                intraOpThreads: int = 0, allowSpinning: bool = true): Model =
  ## Load an ONNX model from a file path.
  ##
  ## For small models run in real-time loops, pass `intraOpThreads = 1` and
  ## `allowSpinning = false` — ORT's default thread pool spin-waits between
  ## calls and can pin all cores at ~100% even for tiny workloads.
  result = Model(internal: newOnnxModel(path, useCuda, useDml, useRocm, useCoreML,
                                        intraOpThreads, allowSpinning))

proc close*(model: Model) =
  ## Release the model and free associated resources.
  if model != nil and model.internal != nil:
    model.internal.close()

proc newInputTensor*(data: seq[int64], shape: seq[int64]): InputTensor =
  ## Create a new input tensor with the given data and shape.
  result = InputTensor(data: data, shape: shape)

proc newInputTensor*(data: seq[float32], shape: seq[int64]): InputTensorFloat32 =
  ## Create a new input tensor with float32 data.
  ## Use this for vision models (e.g., OCR, image classification).
  result = InputTensorFloat32(data: data, shape: shape)

proc newOutputTensor*(data: seq[float32], shape: seq[int64]): OutputTensor =
  ## Create a new output tensor (mainly for testing/debugging).
  result = OnnxOutputTensor(data: data, shape: shape)

proc run*(model: Model, input: InputTensor, inputName = "input", outputName = "output"): OutputTensor =
  ## Run inference on the model with a single input tensor (int64).
  result = runInference(model.internal, input, inputName, outputName)

proc run*(model: Model, input: InputTensorFloat32, inputName = "input", outputName = "output"): OutputTensor =
  ## Run inference on the model with a float32 input tensor (for vision models).
  result = runInferenceFloat32(model.internal, input, inputName, outputName)

proc getOutputNames*(model: Model): seq[string] =
  ## Get the names of all output nodes in the model.
  result = getModelOutputNames(model.internal)

proc batchSize*(tensor: OutputTensor): int64 =
  ## Get the batch size from the output tensor shape.
  ## Returns 0 if shape is empty.
  if tensor.shape.len > 0:
    result = tensor.shape[0]
  else:
    result = 0

proc seqLen*(tensor: OutputTensor): int64 =
  ## Get the sequence length from the output tensor shape.
  ## Returns 0 if shape has fewer than 2 dimensions.
  if tensor.shape.len > 1:
    result = tensor.shape[1]
  else:
    result = 0

proc featureCount*(tensor: OutputTensor): int64 =
  ## Get the feature count from the output tensor shape (typically the last dimension).
  ## Returns 0 if shape is empty.
  if tensor.shape.len > 0:
    result = tensor.shape[tensor.shape.len - 1]
  else:
    result = 0
