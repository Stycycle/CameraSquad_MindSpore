import imageio, os, pickle
import mindspore as ms
from mindspore import ops
import imageio.v3 as iio
from PIL import Image
import numpy as np
import numpy as np

def normalize_depth_sequence(depth_sequence, c2w_sequence, scene_bounds=None, method='c2w_sequence'):
    """
    对深度序列进行标准化，确保序列间的连续性
    
    Args:
        depth_sequence: 深度序列 (N, H, W)
        c2w_sequence: 相机外参序列 (N, 4, 4)
        scene_bounds: 场景边界 [[x_min,y_min,z_min], [x_max,y_max,z_max]]
        method: 标准化方法
            - 'global': 使用全局深度范围
            - 'camera_based': 基于相机位置和场景计算
            - 'adaptive': 自适应方法，考虑相机运动
    
    Returns:
        normalized_sequence: 标准化深度序列 (N, H, W)
        depth_bounds: 全局深度范围 (near, far)
        per_frame_stats: 每帧的统计信息
    """
    N, H, W = depth_sequence.shape
    
    # 收集所有有效深度值的统计信息
    all_valid_depths = []
    per_frame_stats = []
    
    for i in range(N):
        depth_map = depth_sequence[i]
        valid_mask = (depth_map > 0) & np.isfinite(depth_map)
        valid_depths = depth_map[valid_mask]
        
        if len(valid_depths) > 0:
            all_valid_depths.extend(valid_depths)
            per_frame_stats.append({
                'frame_idx': i,
                'min_depth': np.min(valid_depths),
                'max_depth': np.max(valid_depths),
                'mean_depth': np.mean(valid_depths),
                'valid_pixels': len(valid_depths)
            })
        else:
            per_frame_stats.append({
                'frame_idx': i,
                'min_depth': 0,
                'max_depth': 0,
                'mean_depth': 0,
                'valid_pixels': 0
            })
    
    # 根据方法确定全局深度范围
    if method == 'global':
        near, far = get_global_depth_bounds(all_valid_depths)
    elif method == 'camera_based':
        near, far = get_camera_based_bounds(c2w_sequence, scene_bounds)
    elif method == 'adaptive':
        near, far = get_adaptive_bounds(depth_sequence, c2w_sequence, per_frame_stats)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # 标准化整个序列
    normalized_sequence = np.zeros_like(depth_sequence)
    
    for i in range(N):
        depth_map = depth_sequence[i]
        valid_mask = (depth_map > 0) & np.isfinite(depth_map)
        
        # 标准化到 [0, 1]
        normalized_depth = np.zeros_like(depth_map)
        normalized_depth[valid_mask] = (depth_map[valid_mask] - near) / (far - near)
        normalized_depth = np.clip(normalized_depth, 0, 1)
        
        normalized_sequence[i] = normalized_depth
    
    return normalized_sequence, (near, far), per_frame_stats
def normalize_depth_sequence_to_disparity(depth_sequence, c2w_sequence, scene_bounds=None, method='camera_based'):
    """
    将深度序列转换为视差并进行标准化，确保序列间的连续性
    
    Args:
        depth_sequence: 深度序列 (N, H, W)
        c2w_sequence: 相机外参序列 (N, 4, 4)
        scene_bounds: 场景边界 [[x_min,y_min,z_min], [x_max,y_max,z_max]]
        method: 标准化方法
            - 'global': 使用全局深度范围
            - 'camera_based': 基于相机位置和场景计算
            - 'adaptive': 自适应方法，考虑相机运动
    
    Returns:
        normalized_disparity: 标准化视差序列 (N, H, W)
        depth_bounds: 全局深度范围 (near, far)
        per_frame_stats: 每帧的统计信息
    """
    N, H, W = depth_sequence.shape
    
    # 创建有效深度掩码 - 向量化操作
    valid_mask = (depth_sequence > 0) & np.isfinite(depth_sequence)
    
    # 收集所有有效深度值 - 避免循环
    all_valid_depths = depth_sequence[valid_mask]
    
    # 计算每帧统计信息 - 向量化操作
    per_frame_stats = []
    for i in range(N):
        frame_mask = valid_mask[i]
        if frame_mask.any():
            frame_depths = depth_sequence[i][frame_mask]
            per_frame_stats.append({
                'frame_idx': i,
                'min_depth': np.min(frame_depths),
                'max_depth': np.max(frame_depths),
                'mean_depth': np.mean(frame_depths),
                'valid_pixels': frame_mask.sum()
            })
        else:
            per_frame_stats.append({
                'frame_idx': i,
                'min_depth': 0,
                'max_depth': 0,
                'mean_depth': 0,
                'valid_pixels': 0
            })
    
    # 根据方法确定全局深度范围
    if method == 'global':
        near, far = get_global_depth_bounds(all_valid_depths)
    elif method == 'camera_based':
        near, far = get_camera_based_bounds(c2w_sequence, scene_bounds)
    elif method == 'adaptive':
        near, far = get_adaptive_bounds(depth_sequence, c2w_sequence, per_frame_stats)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # 转换为视差 - 向量化操作
    # 避免除零错误，对无效深度使用极小值
    safe_depth = np.where(valid_mask, depth_sequence, far )
    

    disparity_sequence =  safe_depth
    
    # 计算视差范围
    # near_disparity = 1.0 / far  # 远处对应小视差
    # far_disparity = 1.0 / near  # 近处对应大视差
    far_disparity = disparity_sequence.max()  # 远处对应小视差
    near_disparity = disparity_sequence.min()  # 近处对应大视差
    # print(safe_depth.max(),safe_depth.min(),far,near,disparity_sequence.max(),disparity_sequence.max(),far_disparity,near_disparity)
    # 标准化视差到 [0, 1] - 向量化操作
    normalized_disparity = np.zeros_like(disparity_sequence)
    normalized_disparity[valid_mask] = (
        (disparity_sequence[valid_mask] - near_disparity) / 
        (far_disparity - near_disparity)
    )
    
    normalized_disparity = np.clip(normalized_disparity, 0, 1)
    
    return ms.Tensor(normalized_disparity)

def get_global_depth_bounds(all_valid_depths, percentile_clip=0.1):
    """
    基于全局深度分布计算深度范围
    
    Args:
        all_valid_depths: 所有有效深度值的列表
        percentile_clip: 裁剪百分比，去除极值
    
    Returns:
        near, far: 深度范围
    """
    if len(all_valid_depths) == 0:
        return 0.1, 100.0
    
    depths = np.array(all_valid_depths)
    
    # 使用百分位数去除极值
    near = np.percentile(depths, percentile_clip)
    far = np.percentile(depths, 100 - percentile_clip)
    
    # 确保合理的范围
    depth_range = far - near
    near = max(0.01, near - depth_range * 0.05)  # 留5%余量
    far = far + depth_range * 0.05
    
    return near, far

def get_camera_based_bounds(c2w_sequence, scene_bounds):
    """
    基于相机轨迹和场景边界计算深度范围
    
    Args:
        c2w_sequence: 相机外参序列 (N, 4, 4)
        scene_bounds: 场景边界
    
    Returns:
        near, far: 深度范围
    """
    if scene_bounds is None:
        # 如果没有场景边界，基于相机轨迹估算
        camera_positions = c2w_sequence[:, :3, 3]  # (N, 3)
        center = np.mean(camera_positions, axis=0)
        max_distance = np.max(np.linalg.norm(camera_positions - center, axis=1))
        
        near = (0.01 + max_distance) * 1
        far = (0.01 + max_distance) * 100
    else:
        # 计算所有相机位置到场景边界的距离
        camera_positions = c2w_sequence[:, :3, 3]  # (N, 3)
        
        # 场景的8个角点
        corners = np.array([
            [scene_bounds[0][0], scene_bounds[0][1], scene_bounds[0][2]],
            [scene_bounds[0][0], scene_bounds[0][1], scene_bounds[1][2]],
            [scene_bounds[0][0], scene_bounds[1][1], scene_bounds[0][2]],
            [scene_bounds[0][0], scene_bounds[1][1], scene_bounds[1][2]],
            [scene_bounds[1][0], scene_bounds[0][1], scene_bounds[0][2]],
            [scene_bounds[1][0], scene_bounds[0][1], scene_bounds[1][2]],
            [scene_bounds[1][0], scene_bounds[1][1], scene_bounds[0][2]],
            [scene_bounds[1][0], scene_bounds[1][1], scene_bounds[1][2]]
        ])
        
        # 计算所有相机到所有角点的距离
        all_distances = []
        for cam_pos in camera_positions:
            distances = np.linalg.norm(corners - cam_pos, axis=1)
            all_distances.extend(distances)
        
        near = np.min(all_distances) * 1
        far = np.max(all_distances) * 100
    
    return near, far

def get_adaptive_bounds(depth_sequence, c2w_sequence, per_frame_stats):
    """
    自适应方法：考虑相机运动和深度变化
    
    Args:
        depth_sequence: 深度序列
        c2w_sequence: 相机外参序列
        per_frame_stats: 每帧统计信息
    
    Returns:
        near, far: 深度范围
    """
    # 提取有效帧的深度统计
    valid_stats = [stat for stat in per_frame_stats if stat['valid_pixels'] > 0]
    
    if len(valid_stats) == 0:
        return 0.1, 100.0
    
    # 计算相机运动幅度
    camera_positions = c2w_sequence[:, :3, 3]
    camera_movement = np.max(np.linalg.norm(
        camera_positions[1:] - camera_positions[:-1], axis=1
    ))
    
    # 基于深度变化和相机运动调整范围
    min_depths = [stat['min_depth'] for stat in valid_stats]
    max_depths = [stat['max_depth'] for stat in valid_stats]
    
    near = np.min(min_depths)
    far = np.max(max_depths)
    
    # 根据相机运动调整范围
    depth_range = far - near
    motion_factor = min(2.0, 1.0 + camera_movement)
    
    near = max(0.01, near - depth_range * 0.1 * motion_factor)
    far = far + depth_range * 0.1 * motion_factor
    
    return near, far

def denormalize_depth_sequence(normalized_sequence, depth_bounds):
    """
    将标准化深度序列还原为绝对深度
    
    Args:
        normalized_sequence: 标准化深度序列 (N, H, W)
        depth_bounds: 深度范围 (near, far)
    
    Returns:
        absolute_sequence: 绝对深度序列 (N, H, W)
    """
    near, far = depth_bounds
    absolute_sequence = normalized_sequence * (far - near) + near
    return absolute_sequence

def analyze_sequence_continuity(normalized_sequence, c2w_sequence):
    """
    分析序列的连续性
    
    Args:
        normalized_sequence: 标准化深度序列
        c2w_sequence: 相机外参序列
    
    Returns:
        continuity_metrics: 连续性指标
    """
    N = len(normalized_sequence)
    
    # 计算帧间深度变化
    depth_changes = []
    camera_movements = []
    
    for i in range(N - 1):
        # 深度变化
        depth_diff = np.mean(np.abs(
            normalized_sequence[i+1] - normalized_sequence[i]
        ))
        depth_changes.append(depth_diff)
        
        # 相机运动
        cam_movement = np.linalg.norm(
            c2w_sequence[i+1, :3, 3] - c2w_sequence[i, :3, 3]
        )
        camera_movements.append(cam_movement)
    
    return {
        'mean_depth_change': np.mean(depth_changes),
        'max_depth_change': np.max(depth_changes),
        'mean_camera_movement': np.mean(camera_movements),
        'depth_change_std': np.std(depth_changes)
    }

class DataProcessingPipeline:
    def __init__(self, operators=None):
        self.operators: list[DataProcessingOperator] = [] if operators is None else operators
        
    def __call__(self, data):
        for operator in self.operators:
            data = operator(data)
        return data
    
    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline(self.operators + pipe.operators)


class DataProcessingOperator:
    def __call__(self, data):
        raise NotImplementedError("DataProcessingOperator cannot be called directly.")
    
    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline([self]).__rshift__(pipe)


class DataProcessingOperatorRaw(DataProcessingOperator):
    def __call__(self, data):
        return data


class ToInt(DataProcessingOperator):
    def __call__(self, data):
        return int(data)


class ToFloat(DataProcessingOperator):
    def __call__(self, data):
        return float(data)


class ToStr(DataProcessingOperator):
    def __init__(self, none_value=""):
        self.none_value = none_value
    
    def __call__(self, data):
        if data is None: data = self.none_value
        return str(data)


class LoadImage(DataProcessingOperator):
    def __init__(self, convert_RGB=True):
        self.convert_RGB = convert_RGB
    
    def __call__(self, data: str):
        image = Image.open(data)
        if self.convert_RGB: image = image.convert("RGB")
        return image


class ImageCropAndResize(DataProcessingOperator):
    def __init__(self, height=None, width=None, max_pixels=None, height_division_factor=1, width_division_factor=1):
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor

    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = image.resize(
            (round(width * scale), round(height * scale)),
            Image.Resampling.BILINEAR,
        )
        left = (image.width - target_width) // 2
        top = (image.height - target_height) // 2
        return image.crop((left, top, left + target_width, top + target_height))
    
    def get_height_width(self, image):
        if self.height is None or self.width is None:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width
    
    def __call__(self, data: Image.Image):
        image = self.crop_and_resize(data, *self.get_height_width(data))
        return image


class ToList(DataProcessingOperator):
    def __call__(self, data):
        return [data]
    

class LoadVideo(DataProcessingOperator):
    def __init__(self, num_frames=61, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor
    
        
    def get_num_frames(self, reader):
        num_frames = self.num_frames
        if int(reader.count_frames()) < num_frames:
            num_frames = int(reader.count_frames())
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
        
    # def __call__(self, data: str):
    #     reader = imageio.get_reader(data)
    #     num_frames = self.get_num_frames(reader)
    #     frames = []
    #     for frame_id in range(num_frames):
    #         frame = reader.get_data(frame_id)
    #         frame = Image.fromarray(frame)
    #         frame = self.frame_processor(frame)
    #         frames.append(frame)
    #     reader.close()
    #     return frames

    def __call__(self, data ,frame_wise,in_the_wild = False):
        if in_the_wild == False:
            reader = imageio.get_reader(data)
            num_frames = self.get_num_frames(reader)
            
            # 计算等间隔的帧索引
            if self.num_frames > num_frames:
                raise ValueError("Requested number of frames exceeds available frames.")
            
            frame_indices = np.linspace(0, int(frame_wise*(reader.count_frames()-1)), self.num_frames, dtype=int)
            frames = []
            # print(frame_wise,frame_indices)
            for frame_id in frame_indices:
                frame = reader.get_data(frame_id)
                frame = Image.fromarray(frame)
                frame = self.frame_processor(frame)
                frames.append(frame)
            
            reader.close()
            return frames
        else:
            reader = imageio.get_reader(data)
            num_frames = self.get_num_frames(reader)
            frames = []
            for frame_id in range(num_frames):
                frame = reader.get_data(frame_id)
                frame = Image.fromarray(frame)
                frame = self.frame_processor(frame)
                frames.append(frame)
            reader.close()
            return frames

class LoadVideo_ad(DataProcessingOperator):
    def __init__(self, num_frames=61, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor
    
        
    def get_num_frames(self, reader):
        num_frames = self.num_frames
        if int(reader.count_frames()) < num_frames:
            num_frames = int(reader.count_frames())
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
        
    # def __call__(self, data: str):
    #     reader = imageio.get_reader(data)
    #     num_frames = self.get_num_frames(reader)
    #     frames = []
    #     for frame_id in range(num_frames):
    #         frame = reader.get_data(frame_id)
    #         frame = Image.fromarray(frame)
    #         frame = self.frame_processor(frame)
    #         frames.append(frame)
    #     reader.close()
    #     return frames

    def __call__(self, data ,frame_wise,in_the_wild = False):
        reader = imageio.get_reader(data)
        frames = []
        for frame_id in range(self.num_frames):
            frame = reader.get_data(frame_id)
            frame = Image.fromarray(frame)
            frame = self.frame_processor(frame)
            frames.append(frame)
        reader.close()
        return frames

class SequencialProcess(DataProcessingOperator):
    def __init__(self, operator=lambda x: x):
        self.operator = operator
        
    def __call__(self, data):
        return [self.operator(i) for i in data]


class LoadGIF(DataProcessingOperator):
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor
        
    def get_num_frames(self, path):
        num_frames = self.num_frames
        images = iio.imread(path, mode="RGB")
        if len(images) < num_frames:
            num_frames = len(images)
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
        
    def __call__(self, data: str):
        num_frames = self.get_num_frames(data)
        frames = []
        images = iio.imread(data, mode="RGB")
        for img in images:
            frame = Image.fromarray(img)
            frame = self.frame_processor(frame)
            frames.append(frame)
            if len(frames) >= num_frames:
                break
        return frames


class RouteByExtensionName(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map
        
    def __call__(self, data: str):
        file_ext_name = data.split(".")[-1].lower()
        for ext_names, operator in self.operator_map:
            if ext_names is None or file_ext_name in ext_names:
                return operator(data)
        raise ValueError(f"Unsupported file: {data}")


class RouteByType(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map
        
    def __call__(self, data):
        for dtype, operator in self.operator_map:
            if dtype is None or isinstance(data, dtype):
                return operator(data)
        raise ValueError(f"Unsupported data: {data}")


class LoadTorchPickle(DataProcessingOperator):
    def __init__(self, map_location="cpu"):
        self.map_location = map_location
        
    def __call__(self, data):
        with open(data, "rb") as handle:
            return pickle.load(handle)


class ToAbsolutePath(DataProcessingOperator):
    def __init__(self, base_path=""):
        self.base_path = base_path
        
    def __call__(self, data):
        return os.path.join(self.base_path, data)


class LoadAudio(DataProcessingOperator):
    def __init__(self, sr=16000):
        self.sr = sr
    def __call__(self, data: str):
        import librosa
        input_audio, sample_rate = librosa.load(data, sr=self.sr)
        return input_audio


class DepthCropAndResize(DataProcessingOperator):
    def __init__(self, height=None, width=None, max_pixels=None, height_division_factor=1, width_division_factor=1):
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor

    def crop_and_resize_sequence(self, depth_sequence, target_height, target_width):
        """
        对深度序列tensor进行裁剪和缩放
        Args:
            depth_sequence: torch.Tensor, shape可以是:
                - (T, H, W): 时间序列的深度图
                - (T, 1, H, W): 带通道维度的时间序列
                - (B, T, H, W): 批次的时间序列
                - (B, T, 1, H, W): 批次+通道的时间序列
            target_height: int, 目标高度
            target_width: int, 目标宽度
        Returns:
            processed_sequence: torch.Tensor, 处理后的深度序列
        """
        original_shape = depth_sequence.shape
        
        # 根据输入维度确定格式并转换为标准格式 (B, T, C, H, W)
        if len(original_shape) == 3:  # (T, H, W)
            T, H, W = original_shape
            depth_sequence = depth_sequence.unsqueeze(0).unsqueeze(2)  # (1, T, 1, H, W)
            squeeze_batch = True
            squeeze_channel = True
        elif len(original_shape) == 4:
            if original_shape[1] == 1:  # (T, 1, H, W)
                T, C, H, W = original_shape
                depth_sequence = depth_sequence.unsqueeze(0)  # (1, T, 1, H, W)
                squeeze_batch = True
                squeeze_channel = False
            else:  # (B, T, H, W)
                B, T, H, W = original_shape
                depth_sequence = depth_sequence.unsqueeze(2)  # (B, T, 1, H, W)
                squeeze_batch = False
                squeeze_channel = True
        else:  # (B, T, C, H, W)
            squeeze_batch = False
            squeeze_channel = False
        
        B, T, C, H, W = depth_sequence.shape
        
        # 计算缩放比例
        scale = max(target_width / W, target_height / H)
        new_height = round(H * scale)
        new_width = round(W * scale)
        
        # 重塑为 (B*T, C, H, W) 以便批量处理
        depth_sequence = depth_sequence.reshape((B * T, C, H, W))
        
        # 使用最近邻插值进行缩放
        depth_sequence = ops.interpolate(
            depth_sequence,
            size=(new_height, new_width),
            mode='bicubic',  # 保持深度值准确性
            align_corners=False
        )
        
        # 中心裁剪
        _, _, h, w = depth_sequence.shape
        start_h = (h - target_height) // 2
        start_w = (w - target_width) // 2
        depth_sequence = depth_sequence[:, :, start_h:start_h+target_height, start_w:start_w+target_width]
        
        # 重塑回 (B, T, C, H, W)
        depth_sequence = depth_sequence.reshape((B, T, C, target_height, target_width))
        
        # 恢复原始维度格式
        if squeeze_batch and squeeze_channel:
            depth_sequence = depth_sequence.squeeze(0).squeeze(1)  # (T, H, W)
        elif squeeze_batch:
            depth_sequence = depth_sequence.squeeze(0)  # (T, C, H, W)
        elif squeeze_channel:
            depth_sequence = depth_sequence.squeeze(2)  # (B, T, H, W)
        
        return depth_sequence
    
    def get_height_width(self, depth_sequence):
        """
        根据深度序列tensor获取目标高度和宽度
        Args:
            depth_sequence: torch.Tensor
        Returns:
            height, width: int, int
        """
        if self.height is None or self.width is None:
            # 获取深度图的高度和宽度（从最后两个维度）
            shape = depth_sequence.shape
            height, width = shape[-2], shape[-1]
            
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        
        return height, width
    
    def __call__(self, data: ms.Tensor):
        """
        处理深度序列tensor
        Args:
            data: torch.Tensor, 深度序列数据
        Returns:
            processed_sequence: torch.Tensor, 处理后的深度序列
        """
        processed_sequence = self.crop_and_resize_sequence(data, *self.get_height_width(data))
        return processed_sequence
    

class LoadDepthVideo(DataProcessingOperator):
    def __init__(self, num_frames=61, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x,depth_processor = lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor
        self.depth_processor = depth_processor
        
        
    def get_num_frames(self, reader):
        num_frames = self.num_frames
        if int(reader.count_frames()) < num_frames:
            num_frames = int(reader.count_frames())
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames
        
    # def __call__(self, data: str):
    #     reader = imageio.get_reader(data)
    #     num_frames = self.get_num_frames(reader)
    #     frames = []
    #     for frame_id in range(num_frames):
    #         frame = reader.get_data(frame_id)
    #         frame = Image.fromarray(frame)
    #         frame = self.frame_processor(frame)
    #         frames.append(frame)
    #     reader.close()
    #     return frames

    def __call__(self, data ,frame_wise, depthmap ,in_the_wild = False):
        if in_the_wild == False:
            reader = imageio.get_reader(data)
            num_frames = self.get_num_frames(reader)
            
            # 计算等间隔的帧索引
            if self.num_frames > num_frames:
                raise ValueError("Requested number of frames exceeds available frames.")
            
            frame_indices = np.linspace(0, int(frame_wise*(reader.count_frames()-1)), self.num_frames, dtype=int)
            frames = []
            # print(frame_wise,frame_indices)
            for frame_id in frame_indices:
                frame = reader.get_data(frame_id)
                frame = Image.fromarray(frame)
                frame = self.frame_processor(frame)
                frames.append(frame)
            
            reader.close()
            depthmap = depthmap[frame_indices,:]
            depthmap = self.depth_processor(depthmap)
            return frames,depthmap
        else:
            reader = imageio.get_reader(data)
            num_frames = self.get_num_frames(reader)
            frames = []

            for frame_id in range(num_frames):
                frame = reader.get_data(frame_id)
                frame = Image.fromarray(frame)
                frame = self.frame_processor(frame)
                frames.append(frame)
            reader.close()
            if depthmap is not None:
                depthmap = depthmap[:num_frames,:]
                depthmap = self.depth_processor(depthmap)
            else:
                depthmap = frames
            return frames,depthmap
