set(_kashi_plugin_sources
  "${CMAKE_CURRENT_LIST_DIR}/fold_identity_dtype_casts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fold_inverse_views.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fuse_residual_fp8_quant.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fuse_whole_head_rope.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fuse_sibling_epilogue.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fuse_sibling_pointwise.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/localize_index_generators.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/lower_residual_fp8_quant.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/registration.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/redundant_resize.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sink_rotary_normalization.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/torch_ir_utils.cpp")
if(TARGET KashiIree::plugin)
  # The packaged IREE plugin manager calls Kashi's builtin registration symbol.
  # Link the consumer's object directly to resolve it regardless of archive order.
  add_library(kashi_iree_plugin OBJECT ${_kashi_plugin_sources})
  set_target_properties(kashi_iree_plugin PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(kashi_iree_plugin PRIVATE cxx_std_17)
else()
  add_library(kashi_iree_plugin STATIC ${_kashi_plugin_sources})
endif()
if(KASHI_LINT)
  set_property(TARGET kashi_iree_plugin PROPERTY CXX_CLANG_TIDY "${KASHI_CLANG_TIDY}")
endif()
# Match the bundled compiler and MLIR, which omit C++ runtime type information
# (RTTI, used by dynamic_cast/typeid). These passes also report failures through
# MLIR's explicit diagnostics, not thrown C++ exceptions. Disable exceptions for
# every pass source: locally emitted exception type information can otherwise
# shadow the C++ runtime's definitions when Python loads the _native extension.
target_compile_options(kashi_iree_plugin PRIVATE -fno-rtti -fno-exceptions)
if(KASHI_MUTATION)
  target_compile_options(kashi_iree_plugin PRIVATE
    -O0 -g -UNDEBUG -grecord-command-line "-fpass-plugin=${KASHI_MULL_PLUGIN}")
  set_property(SOURCE ${_kashi_plugin_sources} APPEND PROPERTY OBJECT_DEPENDS
    "${KASHI_MULL_CONFIG};${KASHI_MULL_PLUGIN}")
endif()
if(TARGET KashiIree::plugin)
  target_link_libraries(kashi_iree_plugin PRIVATE KashiIree::plugin)
  return()
endif()
target_link_libraries(kashi_iree_plugin PRIVATE
  iree::compiler::PluginAPI iree::compiler::PluginAPI::PluginEntryPoint
  iree::compiler::Codegen::Dialect::Codegen::IR::IREECodegenDialect
  iree::compiler::Codegen::Dialect::GPU::IR::IREEGPUDialect
  iree::compiler::Dialect::Flow::IR iree::compiler::Dialect::HAL::IR
  iree::compiler::Dialect::LinalgExt::IR iree::compiler::Dialect::TensorExt::IR
  iree::compiler::plugins::input::Torch::torch-mlir::TorchDialectIR
  iree::compiler::plugins::input::Torch::torch-mlir::TorchConversionDialectIR
  MLIRArithDialect MLIRFuncDialect MLIRLinalgDialect MLIRMathDialect
  MLIRNVVMDialect MLIRParser MLIRPass MLIRSCFDialect MLIRTensorDialect MLIRTransformUtils)
iree_compiler_register_plugin(PLUGIN_ID kashi TARGET kashi_iree_plugin)
