R"mlir(
#identity = affine_map<(r, g) -> (r, g)>
#group_identity = affine_map<(r, g, c) -> (r, g, c)>
#group = affine_map<(r, g, c) -> (r, g)>
#row = affine_map<(r, g, c) -> (r)>
#column = affine_map<(r, g, c) -> (g, c)>
#distribution = #iree_gpu.lowering_config<{
  subgroup_basis = [[1, 4, 1], [0, 1, 2]],
  lane_basis = [[1, 1, 64], [0, 1, 2]],
  thread = [1, 1, 2]
}>

func.func @epilogue(%x: tensor<?x$widthxbf16>, %residual: tensor<?x$widthxbf16>,
                    %weight: tensor<$widthxbf16>)
    -> (tensor<?x$widthxf8E4M3FNUZ>, tensor<?x$groupsxf32>, tensor<?x$widthxbf16>) {
  %c0 = arith.constant 0 : index
  %m = tensor.dim %x, %c0 : tensor<?x$widthxbf16>
  %xgroups = tensor.expand_shape %x [[0], [1, 2]] output_shape [%m, $groups, 128]
    : tensor<?x$widthxbf16> into tensor<?x$groupsx128xbf16>
  %rgroups = tensor.expand_shape %residual [[0], [1, 2]] output_shape [%m, $groups, 128]
    : tensor<?x$widthxbf16> into tensor<?x$groupsx128xbf16>
  %wgroups = tensor.expand_shape %weight [[0, 1]] output_shape [$groups, 128]
    : tensor<$widthxbf16> into tensor<$groupsx128xbf16>
  %q0 = tensor.empty(%m) : tensor<?x$groupsx128xf8E4M3FNUZ>
  %s0 = tensor.empty(%m) : tensor<?x$groupsxf32>
  %r0 = tensor.empty(%m) : tensor<?x$groupsx128xbf16>
  %quant, %scales, %res = iree_linalg_ext.custom_op {
    indexing_maps = [#group_identity, #group_identity, #column, #group_identity, #group, #group_identity],
    iterator_types = [#iree_linalg_ext.iterator_type<parallel>, #iree_linalg_ext.iterator_type<parallel>, #iree_linalg_ext.iterator_type<parallel>]
  } attributes {kashi.residual_fp8_quant, compilation_info = #iree_codegen.compilation_info<
      lowering_config = #iree_gpu.lowering_config<{workgroup = [1, 0, 0]}>,
      translation_info = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<VectorDistribute> workgroup_size = [256, 1, 1] subgroup_size = 64>>}
    ins(%xgroups, %rgroups, %wgroups : tensor<?x$groupsx128xbf16>, tensor<?x$groupsx128xbf16>, tensor<$groupsx128xbf16>)
    outs(%q0, %s0, %r0 : tensor<?x$groupsx128xf8E4M3FNUZ>, tensor<?x$groupsxf32>, tensor<?x$groupsx128xbf16>) {
  ^bb0(%tx: tensor<?x?x?xbf16>, %tr: tensor<?x?x?xbf16>, %tw: tensor<?x?xbf16>,
       %tq: tensor<?x?x?xf8E4M3FNUZ>, %ts: tensor<?x?xf32>, %tro: tensor<?x?x?xbf16>):
    %xtile = tensor.cast %tx : tensor<?x?x?xbf16> to tensor<?x?x128xbf16>
    %rtile = tensor.cast %tr : tensor<?x?x?xbf16> to tensor<?x?x128xbf16>
    %wtile = tensor.cast %tw : tensor<?x?xbf16> to tensor<?x128xbf16>
    %qdest = tensor.cast %tq : tensor<?x?x?xf8E4M3FNUZ> to tensor<?x?x128xf8E4M3FNUZ>
    %rdest = tensor.cast %tro : tensor<?x?x?xbf16> to tensor<?x?x128xbf16>
    %rows_in_tile = tensor.dim %xtile, %c0 : tensor<?x?x128xbf16>
    %c1 = arith.constant 1 : index
    %groups_in_tile = tensor.dim %xtile, %c1 : tensor<?x?x128xbf16>
    %empty_sum = tensor.empty(%rows_in_tile, %groups_in_tile) : tensor<?x?x128xf32>
    %sum, %residual_out = linalg.generic {
      indexing_maps = [#group_identity, #group_identity, #group_identity, #group_identity],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%xtile, %rtile : tensor<?x?x128xbf16>, tensor<?x?x128xbf16>)
      outs(%empty_sum, %rdest : tensor<?x?x128xf32>, tensor<?x?x128xbf16>) attrs = {lowering_config = #distribution} {
    ^bb0(%a: bf16, %b: bf16, %old_sum: f32, %old_residual: bf16):
      %af = arith.extf %a : bf16 to f32
      %bf = arith.extf %b : bf16 to f32
      %added = arith.addf %af, %bf : f32
      %rounded = arith.truncf %added : f32 to bf16
      linalg.yield %added, %rounded : f32, bf16
    } -> (tensor<?x?x128xf32>, tensor<?x?x128xbf16>)
    %zero = arith.constant 0.0 : f32
    %empty_squares = tensor.empty(%rows_in_tile) : tensor<?xf32>
    %squares_init = linalg.fill ins(%zero : f32) outs(%empty_squares : tensor<?xf32>) -> tensor<?xf32>
    %squares = linalg.generic {indexing_maps = [#group_identity, #row], iterator_types = ["parallel", "reduction", "reduction"]}
      ins(%sum : tensor<?x?x128xf32>) outs(%squares_init : tensor<?xf32>) attrs = {lowering_config = #distribution} {
    ^bb0(%a: f32, %acc: f32):
      %square = arith.mulf %a, %a : f32
      %next = arith.addf %acc, %square : f32
      linalg.yield %next : f32
    } -> tensor<?xf32>
    %width = arith.constant $width.0 : f32
    %epsilon = arith.constant $epsilon : f32
    %one = arith.constant 1.0 : f32
    %empty_norm = tensor.empty(%rows_in_tile, %groups_in_tile) : tensor<?x?x128xf32>
    %groups = linalg.generic {indexing_maps = [#group_identity, #row, #column, #group_identity], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%sum, %squares, %wtile : tensor<?x?x128xf32>, tensor<?xf32>, tensor<?x128xbf16>)
      outs(%empty_norm : tensor<?x?x128xf32>) {
    ^bb0(%a: f32, %acc: f32, %w: bf16, %out: f32):
      %mean = arith.divf %acc, %width : f32
      %stabilized = arith.addf %mean, %epsilon : f32
      %inv = math.rsqrt %stabilized : f32
      %wf = arith.extf %w : bf16 to f32
      %gamma = arith.addf %wf, %one : f32
      %unit = arith.mulf %a, %inv : f32
      %normalized = arith.mulf %unit, %gamma : f32
      %rounded = arith.truncf %normalized : f32 to bf16
      %wide = arith.extf %rounded : bf16 to f32
      linalg.yield %wide : f32
    } -> tensor<?x?x128xf32>
    %floor = arith.constant 1.0e-10 : f32
    %empty_maxima = tensor.empty(%rows_in_tile, %groups_in_tile) : tensor<?x?xf32>
    %maxima_init = linalg.fill ins(%floor : f32) outs(%empty_maxima : tensor<?x?xf32>) -> tensor<?x?xf32>
    %maxima = linalg.generic {indexing_maps = [#group_identity, #group], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%groups : tensor<?x?x128xf32>) outs(%maxima_init : tensor<?x?xf32>) attrs = {lowering_config = #distribution} {
    ^bb0(%a: f32, %acc: f32):
      %absolute = math.absf %a : f32
      %next = arith.maximumf %acc, %absolute : f32
      linalg.yield %next : f32
    } -> tensor<?x?xf32>
    %bound = arith.constant 240.0 : f32
    %neg_bound = arith.constant -240.0 : f32
    %scale_out = linalg.generic {indexing_maps = [#identity, #identity], iterator_types = ["parallel", "parallel"]}
      ins(%maxima : tensor<?x?xf32>) outs(%ts : tensor<?x?xf32>) {
    ^bb0(%a: f32, %out: f32):
      %factor = arith.divf %a, %bound : f32
      linalg.yield %factor : f32
    } -> tensor<?x?xf32>
    %quantized = linalg.generic {
      indexing_maps = [#group_identity, #group, #group_identity],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%groups, %scale_out : tensor<?x?x128xf32>, tensor<?x?xf32>)
      outs(%qdest : tensor<?x?x128xf8E4M3FNUZ>) attrs = {lowering_config = #distribution} {
    ^bb0(%a: f32, %scale: f32, %out: f8E4M3FNUZ):
      %scaled = arith.divf %a, %scale : f32
      %lower = arith.maximumf %scaled, %neg_bound : f32
      %clipped = arith.minimumf %lower, %bound : f32
      %fp8 = arith.truncf %clipped : f32 to f8E4M3FNUZ
      linalg.yield %fp8 : f8E4M3FNUZ
    } -> tensor<?x?x128xf8E4M3FNUZ>
    %qout = tensor.cast %quantized : tensor<?x?x128xf8E4M3FNUZ> to tensor<?x?x?xf8E4M3FNUZ>
    %rout = tensor.cast %residual_out : tensor<?x?x128xbf16> to tensor<?x?x?xbf16>
    iree_linalg_ext.yield %qout, %scale_out, %rout : tensor<?x?x?xf8E4M3FNUZ>, tensor<?x?xf32>, tensor<?x?x?xbf16>
  } -> tensor<?x$groupsx128xf8E4M3FNUZ>, tensor<?x$groupsxf32>, tensor<?x$groupsx128xbf16>
  %q = tensor.collapse_shape %quant [[0], [1, 2]] : tensor<?x$groupsx128xf8E4M3FNUZ> into tensor<?x$widthxf8E4M3FNUZ>
  %r = tensor.collapse_shape %res [[0], [1, 2]] : tensor<?x$groupsx128xbf16> into tensor<?x$widthxbf16>
  return %q, %scales, %r : tensor<?x$widthxf8E4M3FNUZ>, tensor<?x$groupsxf32>, tensor<?x$widthxbf16>
}
)mlir"
