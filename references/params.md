# strawberry-orbit-type 参数与契约说明

## 1. `--config-json` 字段说明

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `source` | `string` | 是 | — | 用户原图相对工作区路径（亦兼容 `photo` 或 `photos[0]`）。 |
| `mask` | `string` | 否 | `null` | 可选前景遮罩相对路径（亦兼容 `subject_mask`）；省略时自动使用随包 `assets/seg_model.npz`。 |
| `text` | `string[2]` | 否 | `["I LOVE SUMMER AFTERNOONS", "A moment worth keeping."]` | `[环绕主文案, 顶部等宽副标]`，默认纯英文（与原片英文排版美学一致；亦支持单独传 `ribbon_text` / `subtitle`）。 |
| `focus` | `number[2]` | 否 | `[0.50, 0.36]` | 原图构图焦点 `[fx, fy]`（0–1 归一化坐标），决定 3:4 裁切中心与微幅运镜基准。 |
| `orbit_center` | `number[2]` | 否 | `[0.50, 0.59]` | 3D 椭圆字带中心（0–1 归一化坐标或像素坐标），默认落在胸肩处。 |
| `radii` | `number[2]` | 否 | `[268.0, 85.2]` | 椭圆横纵半轴 `[rx, ry]`（像素）；默认 `ry = 0.318 * rx`。 |
| `start_angle` | `number` | 否 | `-0.57` | 首字符起始角（弧度）。 |
| `angular_speed` | `number` | 否 | `-0.125` | 字带旋转角速度（弧度/秒），负值向左平滑环绕。 |
| `speed` | `number` | 否 | `1.0` | 全局时间倍率（`0.25–3.0`）。 |
| `protect_mode` | `string` | 否 | `"wrap"` | `"wrap"` 允许前半环穿过胸前、后半环被主体遮挡；`"strict"` 强制整个人像主体完全覆盖全部装饰。 |
| `palette` | `object` | 否 | 见下 | 可覆写 `front` (`#f5cce6`)、`back` (`#e9bcd8`)、`shadow` (`#3a0f2b`)、`tint` (`#100b19`)、`subtitle` (`#fffbf8`)、`dots` (`#f6cde6`)。 |

## 2. 遮罩校验与原图 RGB 锁定规则

1. 脚本自动对原图与遮罩执行 `ImageOps.exif_transpose` 方向校正，校验二者宽高完全一致。
2. 兼容模式：`1`、`L`、三通道等值灰度 `RGB`、带有效透明通道的 `RGBA`/`LA` 以及不透明等值灰度 `RGBA`。
3. 自动拦截空白遮罩（覆盖率 `<0.5%`）、全白遮罩（`>99.5%`）与误传彩色不透明图片。
4. 遮罩仅提供前景覆盖权重，前景主体 RGB 像素 **100% 取自变换后的用户原图 `B`**，绝不使用抠图文件自带 RGB。

## 3. 常见错误码

- `MISSING_SOURCE` / `SOURCE_NOT_FOUND` / `SOURCE_UNREADABLE`：原图路径缺失、不存在或无法解码。
- `MASK_NOT_FOUND` / `MASK_SIZE_MISMATCH` / `MASK_EMPTY` / `MASK_ALL_WHITE` / `MASK_OPAQUE_COLOR`：传入遮罩与原图尺寸不符或通道异常。
- `FFMPEG_MISSING` / `FFMPEG_FAILED`：本地视频编码器不可用或输出目录不可写。
