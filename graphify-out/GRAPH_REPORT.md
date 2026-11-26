# Graph Report - CorridorKey2.0  (2026-11-26)

## Corpus Check
- 60 files · ~64,709 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 7, .bat 1)

## Summary
- 1193 nodes · 2541 edges · 59 communities (39 shown, 20 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 105 edges (avg confidence: 0.9)
- Token cost: 79,715 input · 0 output

## Community Hubs (Navigation)
- RVM Weight Loading
- CorridorKey Model Core
- Stage 2 Refiner
- Spatiotemporal Memory Blocks
- Docs & Foundation Models
- MoGe NumPy Geometry
- 2D Attention Blocks
- 3D Attention & RoPE
- Stage 1 Temporal Net
- MoGe Image IO
- MoGe Alignment Solvers
- MoGe Dict Tools
- Inference Runtime Pipeline
- Block & RoPE Helpers
- Video Frame Preprocessing
- MoGe v1 Model
- Remote Web Files
- Color Space Conversion
- DINOv2 Hub Backbones
- MoGe Module Imports
- DINOv2 Layers
- Interactive CLI Launcher
- MoGe Torch Geometry
- DINOv2 Cluster Utils
- MoGe v2 Model
- RoPE Augmentation
- Windowed Attention Kernels
- DINOv2 Config & Builders
- DINOv2 Vision Transformer
- Stochastic Depth Residuals
- Runtime Setup & Smoke Test
- Weight Downloader
- Output Rendering & Despill
- Panorama Depth Merge
- DropPath & LayerScale
- Gradient Checkpointing
- infer.py CLI & Hint Modes
- DINOv2 Encoder Wrapper
- Depth Visualization
- ViT Weight Init
- Threaded Video Writer
- Safetensors Converter
- DINO Head
- EXR Sequence Writer
- Hint Frame-Dir Reader
- Patch Embedding
- File Download Utils
- Frame-Dir Window Reader
- Hint Video Window Reader
- Video Window Reader
- DDP Sync Hook
- Output Formats (docs)
- Dtype Helper

## God Nodes (most connected - your core abstractions)
1. `RoPE2D` - 34 edges
2. `RoPE3D` - 27 edges
3. `RMSNorm` - 26 edges
4. `run_inference()` - 24 edges
5. `Stage1` - 24 edges
6. `apply_rotary()` - 18 edges
7. `main()` - 18 edges
8. `DinoVisionTransformer` - 18 edges
9. `MoGeModel` - 17 edges
10. `WebFile` - 17 edges

## Surprising Connections (you probably didn't know these)
- `DINOv2 (Meta)` --semantically_similar_to--> `DINOv2 (moge/model/dinov2)`  [INFERRED] [semantically similar]
  THIRD_PARTY_NOTICES.md → third_party/MoGe/README.md
- `build_moge_vitb()` --uses--> `MoGeModel`  [INFERRED]
  corridorkey/foundations.py → third_party/MoGe/moge/model/v2.py
- `main()` --uses--> `RuntimePaths`  [INFERRED]
  infer.py → corridorkey/runtime.py
- `load_path_mappings()` --indirect_call--> `f()`  [INFERRED]
  run_interactive.py → third_party/MoGe/moge/model/dinov2/models/vision_transformer.py
- `download_rvm()` --indirect_call--> `f()`  [INFERRED]
  scripts/download_weights.py → third_party/MoGe/moge/model/dinov2/models/vision_transformer.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **CorridorKey frozen foundation model stack** — readme_frozen_foundation_models, readme_c_radio, readme_moge_2_vitb, readme_rvm, scripts_download_weights [EXTRACTED 1.00]
- **Two-stage temporal hint pipeline** — readme_hann_windows, readme_hann_carry, readme_hint_quality, readme_stage1, readme_stage2 [EXTRACTED 1.00]
- **HDR color handling path** — readme_input_color_handling, readme_asinh_hdr_encoding, readme_sdr_proxy_for_vfms, readme_hdr_exr_output, readme_frame_directories [INFERRED 0.85]

## Communities (59 total, 20 thin omitted)

### Community 0 - "RVM Weight Loading"
Cohesion: 0.05
Nodes (22): _build_base_posenc(), build_rvm(), _convert_gate_kernel(), _convert_ln(), _convert_mha_block(), _convert_mlp(), _CrossAttentionBlock, _CrossAttentionTransformer (+14 more)

### Community 1 - "CorridorKey Model Core"
Cohesion: 0.06
Nodes (8): build_cradio_so400m(), build_moge_vitb(), FrozenFoundations, _load_local_cradio_so400m(), CorridorKeyV2, CorridorKeyV3, refresh_all_augs(), Stage1

### Community 2 - "Stage 2 Refiner"
Cohesion: 0.06
Nodes (15): Depatchify, FullSpatialBlock2D, icnr_init_(), LayerNorm2d, PatchifyConv, SwinBlock2D, Upsample4ICNR, _frontloaded_qkv_kernels() (+7 more)

### Community 3 - "Spatiotemporal Memory Blocks"
Cohesion: 0.07
Nodes (3): FullResolutionRecurrentMemorySite, FullSpatioTemporalBlock, apply_rotary()

### Community 4 - "Docs & Foundation Models"
Cohesion: 0.05
Nodes (38): Ale Alvaro, C-RADIOv4-SO400M (NVIDIA), Corridor Digital, CorridorKey 2.0, Corridor Key License (CC BY-NC-SA 4.0 variant), CorridorKey Official Plugin, Frame Directory Input, MoGe-2 ViT-B (Microsoft) (+30 more)

### Community 5 - "MoGe NumPy Geometry"
Cohesion: 0.08
Nodes (22): depth_of_field(), disk_blur(), disk_kernel(), image_color_augmentation(), sample_perspective(), warp_perspective(), depth_occlusion_edge_numpy(), depth_of_field() (+14 more)

### Community 6 - "2D Attention Blocks"
Cohesion: 0.07
Nodes (12): AdaLNZero, AxialAttention2D, AxialBlock2D, CSwinBlock2D, DepthwiseSwiGLU2D, FullSpatialAttention2D, HaloAttention2D, _resolve_shift_2d() (+4 more)

### Community 7 - "3D Attention & RoPE"
Cohesion: 0.09
Nodes (12): AxialAttention3D, AxialBlock3D, CSwinAttention2D, CSwinAttention3D, FullAttention3D, HaloAttention3D, HeadwiseAttentionGate, QKVDepthwiseSpatial (+4 more)

### Community 8 - "Stage 1 Temporal Net"
Cohesion: 0.07
Nodes (13): CSwinBlock3D, _cyclic_shift_3d(), Downsample4, FullSpatialBlock3D, FusionLinSwiglu, _shifted_region_groups_3d_cached(), SwinBlock3D, _frontloaded_qkv_kernels() (+5 more)

### Community 9 - "MoGe Image IO"
Cohesion: 0.11
Nodes (16): read_depth(), read_image(), read_json(), read_mask(), read_normal(), read_segmentation(), save_glb(), save_ply() (+8 more)

### Community 10 - "MoGe Alignment Solvers"
Cohesion: 0.10
Nodes (17): get_params_groups_with_decay(), get_vit_lr_decay_rate(), align(), align_affine_lstsq(), align_depth_affine(), align_depth_affine_irls(), align_depth_scale(), align_points_scale() (+9 more)

### Community 11 - "MoGe Dict Tools"
Cohesion: 0.08
Nodes (16): CallbackOnException, catch_exception(), wrapper(), flatten_nested_dict(), get_nested_dict(), import_file_as_module(), key_average(), multithead_execute() (+8 more)

### Community 12 - "Inference Runtime Pipeline"
Cohesion: 0.12
Nodes (22): apply_auto_vram(), _build_foundation_inputs(), configure_low_vram_inference(), estimate_peak_vram_gb(), hann_stage1_stream(), InferenceConfig, _interp(), _next_or_none() (+14 more)

### Community 13 - "Block & RoPE Helpers"
Cohesion: 0.08
Nodes (11): _build_depatch_fourier_basis(), _cyclic_shift_2d(), FeatureFourierDepatchResidual, icnr_init_linear_(), init_orthogonal_rgb_passthrough_(), LayerScale, _random_orthogonal_matrix(), _shifted_attention_mask_2d() (+3 more)

### Community 14 - "Video Frame Preprocessing"
Cohesion: 0.18
Nodes (24): apply_linear_adjust(), ceil_to_multiple(), center_pad_to_shape(), color_chw_to_bgr(), composite_over_checker_srgb(), corridorkey_despill_average_srgb(), crop_chw_to_native(), crop_model_chw_to_output() (+16 more)

### Community 15 - "MoGe v1 Model"
Cohesion: 0.10
Nodes (3): Head, MoGeModel, ResidualConvBlock

### Community 16 - "Remote Web Files"
Cohesion: 0.11
Nodes (3): WebFile, _SharedWebFile, WebZipFile

### Community 17 - "Color Space Conversion"
Cohesion: 0.12
Nodes (13): asinh_to_linear(), composite_premul(), composite_straight(), _is_tensor(), linear_to_asinh(), linear_to_srgb(), linear_to_vfm_sdr(), linear_to_vfm_sdr_torch() (+5 more)

### Community 18 - "DINOv2 Hub Backbones"
Cohesion: 0.13
Nodes (12): dinov2_vitb14(), dinov2_vitb14_reg(), dinov2_vitg14(), dinov2_vitg14_reg(), dinov2_vitl14(), dinov2_vitl14_reg(), dinov2_vits14(), dinov2_vits14_reg() (+4 more)

### Community 20 - "DINOv2 Layers"
Cohesion: 0.14
Nodes (7): Attention, MemEffAttention, Block, NestedTensorBlock, Mlp, SwiGLUFFN, SwiGLUFFNFused

### Community 21 - "Interactive CLI Launcher"
Cohesion: 0.15
Nodes (18): CorridorKey_DRAG_CLIPS_HERE.sh script, Drag-And-Drop Launcher, check_image_sequence_dir(), clean_path(), Colors, find_alpha_hint(), find_first_frame_hint(), get_batch_clips() (+10 more)

### Community 22 - "MoGe Torch Geometry"
Cohesion: 0.16
Nodes (15): angle_diff_vec3(), dilate_with_mask(), focal_to_fov(), fov_to_focal(), gaussian_blur_2d(), geometric_mean(), harmonic_mean(), intrinsics_to_fov() (+7 more)

### Community 23 - "DINOv2 Cluster Utils"
Cohesion: 0.14
Nodes (11): ClusterType, get_checkpoint_path(), get_cluster_type(), get_slurm_executor_parameters(), get_slurm_partition(), get_user_checkpoint_path(), _guess_cluster_type(), CosineScheduler (+3 more)

### Community 25 - "RoPE Augmentation"
Cohesion: 0.14
Nodes (4): _apply_axis_rotary(), _compute_periods(), _normalized_coords(), _RopeAugBase

### Community 26 - "Windowed Attention Kernels"
Cohesion: 0.13
Nodes (9): _sdpa_with_region_groups(), _sdpa_with_region_ids(), _attend_windows(), _run_window_slice(), _slice_region_groups(), window_partition_2d(), window_partition_3d(), window_unpartition_2d() (+1 more)

### Community 27 - "DINOv2 Config & Builders"
Cohesion: 0.15
Nodes (8): build_model(), build_model_from_cfg(), f(), apply_scaling_rules_to_cfg(), default_setup(), get_cfg_from_args(), setup(), write_config()

### Community 28 - "DINOv2 Vision Transformer"
Cohesion: 0.22
Nodes (5): DinoVisionTransformer, vit_base(), vit_giant2(), vit_large(), vit_small()

### Community 29 - "Stochastic Depth Residuals"
Cohesion: 0.17
Nodes (7): add_residual(), attn_residual_func(), ffn_residual_func(), drop_add_residual_stochastic_depth(), drop_add_residual_stochastic_depth_list(), get_attn_bias_and_cat(), get_branges_scales()

### Community 30 - "Runtime Setup & Smoke Test"
Cohesion: 0.26
Nodes (6): load_model(), load_runtime_checkpoint(), prepare_runtime_environment(), _resolve_package_path(), RuntimePaths, main()

### Community 31 - "Weight Downloader"
Cohesion: 0.27
Nodes (7): CorridorKey 2.0 Weights (Hugging Face), download_corridorkey(), download_cradio(), download_moge(), download_rvm(), main(), _md5_b64()

### Community 32 - "Output Rendering & Despill"
Cohesion: 0.33
Nodes (10): _chw_to_bgr_f32_cpu(), _chw_to_bgra_f32_cpu(), _crop_native_torch(), _despill_average_srgb_torch(), _linear_adjust_inverse_torch(), _render_predictions_exr_torch(), _render_predictions_torch(), _resize_output_torch() (+2 more)

### Community 33 - "Panorama Depth Merge"
Cohesion: 0.25
Nodes (6): directions_to_spherical_uv(), grad_equation(), merge_panorama_depth(), poisson_equation(), spherical_uv_to_directions(), split_panorama_image()

### Community 34 - "DropPath & LayerScale"
Cohesion: 0.18
Nodes (3): drop_path(), DropPath, LayerScale

### Community 35 - "Gradient Checkpointing"
Cohesion: 0.17
Nodes (4): ConvStack, Resampler, ResidualConvBlock, wrap_module_with_gradient_checkpointing()

### Community 36 - "infer.py CLI & Hint Modes"
Cohesion: 0.25
Nodes (3): require_ffmpeg(), main(), _parse_outputs()

### Community 38 - "Depth Visualization"
Cohesion: 0.36
Nodes (6): colorize_depth(), colorize_depth_affine(), colorize_disparity(), colorize_error_map(), colorize_normal(), colorize_segmentation()

### Community 39 - "ViT Weight Init"
Cohesion: 0.25
Nodes (3): BlockChunk, init_weights_vit_timm(), named_apply()

### Community 41 - "Safetensors Converter"
Cohesion: 0.39
Nodes (3): convert_checkpoint(), convert_stats(), main()

### Community 51 - "Output Formats (docs)"
Cohesion: 0.50
Nodes (3): Despill Strength, ffmpeg Video Encoding, Outputs (alpha, fg, checker, cutout)

## Ambiguous Edges - Review These
- `infer.py` → `Drag-And-Drop Launcher`  [AMBIGUOUS]
  README.md · relation: references

## Knowledge Gaps
- **18 isolated node(s):** `Zachary Harris`, `Corridor Digital`, `Ale Alvaro`, `CorridorKey 2.0 Weights (Hugging Face)`, `Stage 2 (Full-Resolution Streaming)` (+13 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 407 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **20 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Stage1` connect `CorridorKey Model Core` to `Stage 2 Refiner`, `Spatiotemporal Memory Blocks`, `2D Attention Blocks`, `3D Attention & RoPE`, `Stage 1 Temporal Net`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Are the 13 inferred relationships involving `RoPE2D` (e.g. with `AxialAttention2D` and `AxialBlock2D`) actually correct?**
  _`RoPE2D` has 13 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Zachary Harris`, `Corridor Digital`, `Ale Alvaro` to the rest of the system?**
  _18 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `RVM Weight Loading` be split into smaller, more focused modules?**
  _Cohesion score 0.05384615384615385 - nodes in this community are weakly interconnected._
- **Why does `apply_rotary()` connect `Spatiotemporal Memory Blocks` to `RoPE Augmentation`, `Windowed Attention Kernels`, `Block & RoPE Helpers`, `Color Space Conversion`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Should `CorridorKey Model Core` be split into smaller, more focused modules?**
  _Cohesion score 0.06038961038961039 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `infer.py` and `Drag-And-Drop Launcher`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._