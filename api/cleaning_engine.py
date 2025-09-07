import threading
import numpy as np
from database.connection import test_connection
from utils.data_utils import parse_device_value
from iotdb.utils.IoTDBConstants import TSDataType, TSEncoding, Compressor
from scipy import interpolate
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

def perform_data_cleaning(device, chunk_size, window_size, polynomial_degree):
    """执行数据清洗"""
    from api.cleaning_api import update_cleaning_progress
    
    session = test_connection()
    if session is None:
        update_cleaning_progress(overall_status='IoTDB连接失败', overall_completed=True)
        return
    
    try:
        device_path = f"root.noise_data.{device}"
        
        # 1. 获取总数据量
        update_cleaning_progress(overall_status='统计数据量...')
        count_sql = f"SELECT count(value) FROM {device_path}"
        count_result = session.execute_query_statement(count_sql)
        total_data_points = 0
        if count_result.has_next():
            record = count_result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                total_data_points = int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                total_data_points = int(count_field.get_int_value())
        
        if total_data_points == 0:
            update_cleaning_progress(overall_status='设备没有数据', overall_completed=True)
            return
        
        # 计算分块数量
        total_chunks = (total_data_points + chunk_size - 1) // chunk_size
        
        print(f"开始清洗设备 {device}，总数据点: {total_data_points}，分块数: {total_chunks}")
        
        # 2. 创建清洗后数据的时间序列
        update_cleaning_progress(overall=5, overall_status='创建清洗数据时间序列...')
        _create_cleaned_timeseries(session, device)
        
        # 3. 分块处理数据
        update_cleaning_progress(overall=10, overall_status='开始分块清洗...')
        
        point_anomalies_fixed = 0
        segment_anomalies_fixed = 0
        
        for chunk_idx in range(total_chunks):
            try:
                # 检查连接状态，如果断开则重新连接
                if not _check_connection(session):
                    print(f"连接断开，重新建立连接...")
                    session.close()
                    session = test_connection()
                    if session is None:
                        update_cleaning_progress(overall_status='重新连接失败', overall_completed=True)
                        return
                
                offset = chunk_idx * chunk_size
                
                # 获取数据块
                chunk_data = _get_chunk_data(session, device_path, chunk_size, offset)
                
                if len(chunk_data['timestamps']) == 0:
                    progress = ((chunk_idx + 1) / total_chunks) * 90 + 10
                    update_cleaning_progress(overall_progress=progress, processed_chunks=chunk_idx + 1)
                    continue
                
                # 分析异常模式并清洗
                cleaned_data, point_fixed, segment_fixed = _clean_chunk_data(
                    chunk_data, window_size, polynomial_degree
                )
                
                # 保存清洗后的数据
                _save_cleaned_data(session, device_path, cleaned_data)
                
                point_anomalies_fixed += point_fixed
                segment_anomalies_fixed += segment_fixed
                
                # 更新进度 - 修复参数名
                progress = ((chunk_idx + 1) / total_chunks) * 90 + 10
                update_cleaning_progress(
                    overall_progress=progress,
                    overall_status=f'清洗中... {chunk_idx + 1}/{total_chunks}',
                    processed_chunks=chunk_idx + 1,
                    point_fixed=point_fixed,
                    segment_fixed=segment_fixed
                )
                
                print(f"清洗完成块 {chunk_idx + 1}/{total_chunks}，点异常修复: {point_fixed}，段异常修复: {segment_fixed}")
                
            except Exception as e:
                print(f"处理块 {chunk_idx + 1} 时出错: {e}")
                # 尝试继续处理下一个块
                continue
        
        # 4. 完成清洗
        update_cleaning_progress(
            overall_progress=100, 
            overall_status='清洗完成', 
            overall_completed=True
        )
        print(f"设备 {device} 数据清洗完成")
        print(f"总计修复：点异常 {point_anomalies_fixed} 个，段异常 {segment_anomalies_fixed} 个")
        
    except Exception as e:
        print(f"清洗异常: {e}")
        import traceback
        traceback.print_exc()
        update_cleaning_progress(overall_status=f'清洗失败: {str(e)}', overall_completed=True)
    finally:
        if session:
            try:
                session.close()
            except:
                pass

def _check_connection(session):
    """检查连接状态"""
    try:
        # 执行一个简单查询来检查连接
        session.execute_query_statement("SHOW STORAGE GROUP")
        return True
    except Exception:
        return False

def _create_cleaned_timeseries(session, device):
    """创建清洗后数据的时间序列"""
    try:
        from core.data_manager import data_manager_service
        
        clean_col = data_manager_service.clean_column_name(device)
        cleaned_path = f"root.noise_data.{clean_col}.cleaned_value"
        
        try:
            session.create_time_series(
                cleaned_path,
                TSDataType.FLOAT,
                TSEncoding.RLE,
                Compressor.SNAPPY
            )
            print(f"✓ 创建清洗数据时间序列: {cleaned_path}")
        except Exception as e:
            if "already exists" in str(e) or "already exist" in str(e):
                print(f"✓ 清洗数据时间序列已存在: {cleaned_path}")
            else:
                print(f"✗ 创建清洗数据时间序列失败: {e}")
                
    except Exception as e:
        print(f"创建清洗时间序列失败: {e}")

def _get_chunk_data(session, device_path, chunk_size, offset):
    """获取数据块"""
    # 分别查询不同字段，避免复杂的JOIN查询
    timestamps = []
    values = []
    statistical_flags = []
    ml_flags = []
    
    try:
        # 先查询原始数据
        value_sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {chunk_size} OFFSET {offset}"
        value_result = session.execute_query_statement(value_sql)
        
        while value_result.has_next():
            record = value_result.next()
            timestamp = record.get_timestamp()
            try:
                value = parse_device_value(record.get_fields()[0])
                timestamps.append(timestamp)
                values.append(float(value))
            except Exception as e:
                print(f"解析原始数值失败: {e}")
                continue
        
        if len(timestamps) == 0:
            return {
                'timestamps': [],
                'values': [],
                'statistical_flags': [],
                'ml_flags': []
            }
        
        # 查询异常标志 - 使用时间范围查询
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        # 查询统计方法异常标志
        try:
            stat_sql = f"SELECT Statistical_ZScore FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            stat_result = session.execute_query_statement(stat_sql)
            
            stat_dict = {}
            while stat_result.has_next():
                record = stat_result.next()
                timestamp = record.get_timestamp()
                try:
                    flag_field = record.get_fields()[0]
                    if hasattr(flag_field, 'get_int_value'):
                        flag = int(flag_field.get_int_value())
                    elif hasattr(flag_field, 'get_long_value'):
                        flag = int(flag_field.get_long_value())
                    else:
                        flag = 0
                    stat_dict[timestamp] = flag
                except Exception as e:
                    stat_dict[timestamp] = 0
            
            # 匹配时间戳
            for ts in timestamps:
                statistical_flags.append(stat_dict.get(ts, 0))
                
        except Exception as e:
            print(f"查询统计异常标志失败: {e}")
            statistical_flags = [0] * len(timestamps)
        
        # 查询机器学习异常标志
        try:
            ml_sql = f"SELECT ML_IsolationForest FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            ml_result = session.execute_query_statement(ml_sql)
            
            ml_dict = {}
            while ml_result.has_next():
                record = ml_result.next()
                timestamp = record.get_timestamp()
                try:
                    flag_field = record.get_fields()[0]
                    if hasattr(flag_field, 'get_int_value'):
                        flag = int(flag_field.get_int_value())
                    elif hasattr(flag_field, 'get_long_value'):
                        flag = int(flag_field.get_long_value())
                    else:
                        flag = 0
                    ml_dict[timestamp] = flag
                except Exception as e:
                    ml_dict[timestamp] = 0
            
            # 匹配时间戳
            for ts in timestamps:
                ml_flags.append(ml_dict.get(ts, 0))
                
        except Exception as e:
            print(f"查询ML异常标志失败: {e}")
            ml_flags = [0] * len(timestamps)
        
    except Exception as e:
        print(f"查询数据块失败: {e}")
        return {
            'timestamps': [],
            'values': [],
            'statistical_flags': [],
            'ml_flags': []
        }
    
    return {
        'timestamps': timestamps,
        'values': values,
        'statistical_flags': statistical_flags,
        'ml_flags': ml_flags
    }

def _clean_chunk_data(chunk_data, window_size, polynomial_degree):
    """清洗数据块 - 改进版本，传递异常标志信息"""
    timestamps = chunk_data['timestamps']
    values = np.array(chunk_data['values'])
    statistical_flags = np.array(chunk_data['statistical_flags'])
    ml_flags = np.array(chunk_data['ml_flags'])
    
    # 合并异常标志（任一方法检测出即为异常）
    anomaly_flags = np.logical_or(statistical_flags, ml_flags)
    
    # 识别点异常和段异常
    anomaly_segments = _identify_anomaly_segments(anomaly_flags)
    
    # 创建清洗后的数据副本
    cleaned_values = values.copy()
    
    point_anomalies_fixed = 0
    segment_anomalies_fixed = 0
    
    print(f"发现{len(anomaly_segments)}个异常段")
    
    # 处理每个异常段
    for start_idx, end_idx in anomaly_segments:
        segment_length = end_idx - start_idx + 1
        
        if segment_length <= 3:
            # 点异常：使用改进的多项式插值
            _fix_point_anomaly_improved(cleaned_values, start_idx, end_idx, polynomial_degree, anomaly_flags)
            point_anomalies_fixed += segment_length
            print(f"修复点异常: 索引{start_idx}-{end_idx}, 长度{segment_length}")
        else:
            # 段异常：使用改进的窗口均值插值
            _fix_segment_anomaly_improved(cleaned_values, start_idx, end_idx, window_size, anomaly_flags)
            segment_anomalies_fixed += segment_length
            print(f"修复段异常: 索引{start_idx}-{end_idx}, 长度{segment_length}")
    
    # 构建清洗后的数据
    cleaned_data = []
    for i, timestamp in enumerate(timestamps):
        cleaned_data.append({
            'timestamp': timestamp,
            'original_value': values[i],
            'cleaned_value': cleaned_values[i],
            'was_anomaly': bool(anomaly_flags[i])
        })
    
    return cleaned_data, point_anomalies_fixed, segment_anomalies_fixed

def _identify_anomaly_segments(anomaly_flags):
    """识别异常段"""
    segments = []
    in_segment = False
    start_idx = 0
    
    for i, is_anomaly in enumerate(anomaly_flags):
        if is_anomaly and not in_segment:
            # 开始新的异常段
            start_idx = i
            in_segment = True
        elif not is_anomaly and in_segment:
            # 结束当前异常段
            segments.append((start_idx, i - 1))
            in_segment = False
    
    # 处理最后一个异常段
    if in_segment:
        segments.append((start_idx, len(anomaly_flags) - 1))
    
    return segments

def _fix_point_anomaly_improved(values, start_idx, end_idx, polynomial_degree, anomaly_flags):
    """改进的点异常修复 - 使用异常标志信息"""
    # 确定插值窗口
    window_size = max(30, (end_idx - start_idx + 1) * 6)
    data_start = max(0, start_idx - window_size)
    data_end = min(len(values), end_idx + window_size + 1)
    
    # 获取正常数据点（非异常点）
    normal_indices = []
    normal_values = []
    
    for i in range(data_start, data_end):
        if not anomaly_flags[i]:  # 只使用正常点
            normal_indices.append(i)
            normal_values.append(values[i])
    
    if len(normal_indices) < polynomial_degree + 2:
        # 正常数据不足，使用安全线性插值
        _fix_with_linear_interpolation_improved(values, start_idx, end_idx, normal_indices, normal_values)
        return
    
    try:
        # 多项式拟合 - 只使用正常数据点
        normal_indices = np.array(normal_indices)
        normal_values = np.array(normal_values)
        
        # 使用多项式特征
        poly_features = PolynomialFeatures(degree=polynomial_degree)
        X_poly = poly_features.fit_transform(normal_indices.reshape(-1, 1))
        
        # 拟合模型
        model = LinearRegression()
        model.fit(X_poly, normal_values)
        
        # 预测异常点的值
        anomaly_indices = np.arange(start_idx, end_idx + 1)
        X_anomaly_poly = poly_features.transform(anomaly_indices.reshape(-1, 1))
        predicted_values = model.predict(X_anomaly_poly)
        
        # 替换异常值
        values[start_idx:end_idx + 1] = predicted_values
        
        print(f"  多项式插值成功: 使用{len(normal_indices)}个正常点，{polynomial_degree}阶多项式")
        
    except Exception as e:
        print(f"  多项式插值失败，使用线性插值: {e}")
        _fix_with_linear_interpolation_improved(values, start_idx, end_idx, normal_indices, normal_values)

def _fix_segment_anomaly_improved(values, start_idx, end_idx, window_size, anomaly_flags):
    """改进的段异常修复 - 使用异常标志信息"""
    # 扩大搜索范围
    search_window = max(window_size * 3, 100)
    before_start = max(0, start_idx - search_window)
    after_end = min(len(values), end_idx + search_window + 1)
    
    # 收集前窗口的正常数据
    before_normal_values = []
    for i in range(before_start, start_idx):
        if not anomaly_flags[i]:
            before_normal_values.append(values[i])
    
    # 收集后窗口的正常数据
    after_normal_values = []
    for i in range(end_idx + 1, after_end):
        if not anomaly_flags[i]:
            after_normal_values.append(values[i])
    
    # 计算正常数据的均值
    before_mean = np.mean(before_normal_values) if len(before_normal_values) > 0 else None
    after_mean = np.mean(after_normal_values) if len(after_normal_values) > 0 else None
    
    segment_length = end_idx - start_idx + 1
    
    if before_mean is not None and after_mean is not None:
        # 两端都有正常数据，线性插值
        interpolated_values = np.linspace(before_mean, after_mean, segment_length)
        print(f"  段异常线性插值: 前均值{before_mean:.3f}({len(before_normal_values)}点), 后均值{after_mean:.3f}({len(after_normal_values)}点)")
    elif before_mean is not None:
        # 只有前端正常数据
        interpolated_values = np.full(segment_length, before_mean)
        print(f"  段异常前向填充: 使用前均值{before_mean:.3f}({len(before_normal_values)}点)")
    elif after_mean is not None:
        # 只有后端正常数据
        interpolated_values = np.full(segment_length, after_mean)
        print(f"  段异常后向填充: 使用后均值{after_mean:.3f}({len(after_normal_values)}点)")
    else:
        # 两端都没有正常数据，使用全局正常数据均值
        global_normal_values = [values[i] for i in range(len(values)) if not anomaly_flags[i]]
        
        if len(global_normal_values) > 0:
            global_mean = np.mean(global_normal_values)
            interpolated_values = np.full(segment_length, global_mean)
            print(f"  段异常全局填充: 使用全局均值{global_mean:.3f}({len(global_normal_values)}点)")
        else:
            # 极端情况：保持原值
            print(f"  段异常无法修复: 没有正常数据可用")
            return
    
    # 替换异常值
    values[start_idx:end_idx + 1] = interpolated_values

def _fix_with_linear_interpolation_improved(values, start_idx, end_idx, normal_indices, normal_values):
    """改进的线性插值修复"""
    if len(normal_indices) >= 2:
        # 找到异常段前后最近的正常点
        before_indices = [i for i in range(len(normal_indices)) if normal_indices[i] < start_idx]
        after_indices = [i for i in range(len(normal_indices)) if normal_indices[i] > end_idx]
        
        if len(before_indices) > 0 and len(after_indices) > 0:
            # 取最近的正常点
            before_idx = max(before_indices)
            after_idx = min(after_indices)
            
            start_value = normal_values[before_idx]
            end_value = normal_values[after_idx]
            
            segment_length = end_idx - start_idx + 1
            interpolated_values = np.linspace(start_value, end_value, segment_length)
            values[start_idx:end_idx + 1] = interpolated_values
            
            print(f"  线性插值成功: 使用正常点值{start_value:.3f}和{end_value:.3f}")
            return
    
    # 回退方案
    print(f"  使用回退线性插值方案")
    _fix_with_linear_interpolation(values, start_idx, end_idx)

def _fix_with_linear_interpolation(values, start_idx, end_idx):
    """线性插值修复"""
    if start_idx > 0 and end_idx < len(values) - 1:
        # 两端都有数据
        start_value = values[start_idx - 1]
        end_value = values[end_idx + 1]
        segment_length = end_idx - start_idx + 1
        interpolated_values = np.linspace(start_value, end_value, segment_length + 2)[1:-1]
        values[start_idx:end_idx + 1] = interpolated_values
    elif start_idx > 0:
        # 只有前端数据
        values[start_idx:end_idx + 1] = values[start_idx - 1]
    elif end_idx < len(values) - 1:
        # 只有后端数据
        values[start_idx:end_idx + 1] = values[end_idx + 1]
    else:
        # 两端都没有数据，保持原值
        pass

def _save_cleaned_data(session, device_path, cleaned_data):
    """保存清洗后的数据"""
    try:
        for data_point in cleaned_data:
            timestamp = data_point['timestamp']
            cleaned_value = data_point['cleaned_value']
            
            # 插入清洗后的数据
            insert_sql = f"INSERT INTO {device_path}(timestamp, cleaned_value) VALUES({timestamp}, {cleaned_value})"
            try:
                session.execute_non_query_statement(insert_sql)
            except Exception as e:
                print(f"插入清洗数据失败: {e}")
                
    except Exception as e:
        print(f"保存清洗数据失败: {e}")
