# v1.0（传统 mask）vs v1.1（检测版 mask）关键指标对照

| 组 | 方法/指标 | v1.0 | v1.1 |
|---|---|---|---|
| v3 基线 | B0_mean | CD 0.0222 F 0.995 | CD 0.0222 F 0.995 |
| v3 基线 | B1_knn@fs1_contour | CD 0.0227 F 0.993 | CD 0.0230 F 0.993 |
| v3 基线 | B1_knn@fs2_geometry | CD 0.0230 F 0.993 | CD 0.0228 F 0.993 |
| v3 基线 | B1_knn@fs3_color | CD 0.0230 F 0.992 | CD 0.0226 F 0.994 |
| v3 基线 | B2_ridge@fs1_contour | CD 0.0248 F 0.987 | CD 0.0248 F 0.988 |
| v3 基线 | B2_ridge@fs2_geometry | CD 0.0292 F 0.973 | CD 0.0286 F 0.977 |
| v3 基线 | B2_ridge@fs3_color | CD 0.0293 F 0.970 | CD 0.0276 F 0.979 |
| v3 基线 | B3_mlp@fs1_contour | CD 0.0292 F 0.970 | CD 0.0266 F 0.981 |
| v3 基线 | B3_mlp@fs2_geometry | CD 0.0275 F 0.976 | CD 0.0271 F 0.978 |
| v3 基线 | B3_mlp@fs3_color | CD 0.0261 F 0.982 | CD 0.0263 F 0.982 |
| v4 报告 (v4族) | V5_scal_only+ridge | CD 0.0221 | CD 0.0222 |
| v4 报告 (v4族) | V5_color_scal+ridge | CD 0.0220 | CD 0.0221 |
| v4 报告 (v4族) | V5_color_scal+pls | CD 0.0221 | CD 0.0221 |
| v4 报告 (v4族) | V5_color_scal_shade+ridge | CD 0.0222 | CD 0.0219 |
| v4 报告 (v4族) | V5_color_scal_shade+pls | CD 0.0219 | CD 0.0219 |
| v4 报告 (v4族) | V5_color_scal_shade_sym+ridge | CD 0.0220 | CD 0.0219 |
| v4 报告 (v4族) | V5_color_scal_shade_sym+pls | CD 0.0220 | CD 0.0218 |
| v4 报告 (v4族) | V6_pcwise_color+ridge | CD 0.0223 | CD 0.0222 |
| v4 报告 (v4族) | V6_pcwise_color_shade+ridge | CD 0.0219 | CD 0.0217 |
| v4 报告 (v4族) | V4_analytic | CD 0.0341 | CD 0.0240 |
| v4 报告 (v4族) | V4_geom+ridge | CD 0.0234 | CD 0.0223 |
| v4 报告 (v4族) | V4_geom_color+ridge | CD 0.0234 | CD 0.0223 |
| v4 报告 (v4族) | V4_geom+mlp | CD 0.0505 | CD 0.0534 |
| v4 报告 _v5 | V5_scal_only+ridge | CD 0.0221 | CD 0.0222 |
| v4 报告 _v5 | V5_color_scal+ridge | CD 0.0220 | CD 0.0221 |
| v4 报告 _v5 | V5_color_scal+pls | CD 0.0221 | CD 0.0221 |
| v4 报告 _v5 | V5_color_scal_shade+ridge | CD 0.0222 | CD 0.0219 |
| v4 报告 _v5 | V5_color_scal_shade+pls | CD 0.0219 | CD 0.0219 |
| v4 报告 _v5 | V5_color_scal_shade_sym+ridge | CD 0.0220 | CD 0.0219 |
| v4 报告 _v5 | V5_color_scal_shade_sym+pls | CD 0.0220 | CD 0.0218 |
| v4 报告 _v5 | V6_pcwise_color+ridge | CD 0.0223 | CD 0.0222 |
| v4 报告 _v5 | V6_pcwise_color_shade+ridge | CD 0.0219 | CD 0.0217 |
| v4 报告 _v5 | V4_analytic | CD 0.0341 | CD 0.0240 |
| v4 报告 _v5 | V4_geom+ridge | CD 0.0234 | CD 0.0223 |
| v4 报告 _v5 | V4_geom_color+ridge | CD 0.0234 | CD 0.0223 |
| v4 报告 _v5 | V4_geom+mlp | CD 0.0505 | CD 0.0534 |
| v8 | B0_mean | CD 0.0222 | CD 0.0222 |
| v8 | V7_pls | CD 0.0220 | CD 0.0218 |
| v8 | V8_two_stage | CD 0.0265 | CD 0.0236 |
| v8 | V8_F_only | CD 0.0513 | CD 0.0449 |
| v8 | V8_G_only | CD 0.0421 | CD 0.0368 |
| v8.3 | B0_mean | CD 0.0222 | CD 0.0222 |
| v8.3 | V7_pls | CD 0.0220 | CD 0.0218 |
| v8.3 | V83_mix_pls | CD 0.0233 | CD 0.0232 |
| v8.3 | V83_mix_ridge | CD 0.0227 | CD 0.0234 |
| v8.3 | V83_mix_pls_synreal | CD 0.0242 | CD 0.0238 |
| v8.3 | V83_weighted_pls | CD 0.0230 | CD 0.0230 |
| final_stats all n=53→53 | CD: v4/b0/p | 0.0219/0.0222/0.0943 | 0.0219/0.0222/0.3549 |
| final_stats all n=53→53 | ry: v4/b0/p | 0.0121/0.0130/0.0237 | 0.0121/0.0130/0.2071 |
| final_stats all n=53→53 | rz: v4/b0/p | 0.0048/0.0051/0.0127 | 0.0048/0.0051/0.2480 |
| final_stats all n=53→53 | morph: v4/b0/p | 0.1826/0.1914/0.5561 | 0.1877/0.1914/0.7067 |
| final_stats clean n=36→44 | CD: v4/b0/p | 0.0207/0.0209/0.0133 | 0.0214/0.0211/0.5833 |
| final_stats clean n=36→44 | ry: v4/b0/p | 0.0095/0.0101/0.0074 | 0.0105/0.0101/0.8852 |
| final_stats clean n=36→44 | rz: v4/b0/p | 0.0044/0.0047/0.0049 | 0.0045/0.0045/0.7158 |
| final_stats clean n=36→44 | morph: v4/b0/p | 0.1710/0.1762/0.8099 | 0.1830/0.1747/0.2782 |
| hcmp | 主方法 CD（V7 主方法（颜色+shading+PLS）） | 0.0219 | 0.0219 |
| hcmp | 主方法 ry/rz | 0.0121/0.0048 | 0.0121/0.0048 |
| hcmp | main_vs_b0 ry p（Wilcoxon/Holm） | 0.0237/0.0474 | 0.2071/0.6214 |
| hcmp | main_vs_b0 rz p（Wilcoxon/Holm） | 0.0127/0.0381 | 0.2480/0.6214 |
| hcmp | main_vs_b0 CD p（Wilcoxon/Holm） | 0.0917/0.0917 | 0.3595/0.6214 |
| hcmp | 生成时间 | 2026-12-10T08:45:36 | 2026-12-12T17:46:22 |