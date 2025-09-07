from iotdb.Session import Session
import pandas as pd
import numpy as np
from iotdb.utils.IoTDBConstants import TSDataType, TSEncoding, Compressor
import concurrent.futures
import threading
from concurrent.futures import ThreadPoolExecutor
import time

def test_connection():
    """测试IoTDB连接"""
    session = Session("127.0.0.1", 6667, "root", "root")
    try:
        session.open()
        print("✓ IoTDB连接成功!")
        return session
    except Exception as e:
        print(f"✗ IoTDB连接失败: {e}")
        return None

def clean_column_name(col_name):
    """清理列名，替换特殊字符"""
    clean_col = (col_name.replace(' ', '_')
                   .replace('-', '_')
                   .replace('.', '_')
                   .replace('#', '_')
                   .replace('(', '_')
                   .replace(')', '_')
                   .replace('[', '_')
                   .replace(']', '_')
                   .replace('/', '_')
                   .replace('\\', '_')
                   .replace(':', '_')
                   .replace(';', '_')
                   .replace(',', '_')
                   .replace('=', '_')
                   .replace('+', '_')
                   .replace('&', '_')
                   .replace('%', '_')
                   .replace('$', '_')
                   .replace('@', '_')
                   .replace('!', '_')
                   .replace('?', '_')
                   .replace('<', '_')
                   .replace('>', '_')
                   .replace('|', '_')
                   .replace('{', '_')
                   .replace('}', '_')
                   .replace('"', '_')
                   .replace("'", '_'))
    
    # 移除连续的下划线并确保不以下划线结尾
    while '__' in clean_col:
        clean_col = clean_col.replace('__', '_')
    clean_col = clean_col.strip('_')
    
    # 确保名称以字母或数字开头
    if clean_col and not (clean_col[0].isalnum()):
        clean_col = 'device_' + clean_col
    
    return clean_col

def parse_timestamp(timestamp_str):
    """
    解析时间戳，支持多种格式
    """
    if pd.isna(timestamp_str):
        raise ValueError("时间戳为空")
    
    # 如果已经是数字，直接返回
    if isinstance(timestamp_str, (int, float)):
        return int(timestamp_str)
    
    timestamp_str = str(timestamp_str).strip()
    
    # 尝试直接解析为整数（Unix时间戳）
    try:
        return int(timestamp_str)
    except ValueError:
        pass
    
    # 尝试解析日期时间字符串
    try:
        # 支持常见的日期时间格式
        datetime_formats = [
            '%Y-%m-%d %H:%M:%S',
            '%Y/%m/%d %H:%M:%S',
            '%Y-%m-%d %H:%M:%S.%f',
            '%Y/%m/%d %H:%M:%S.%f',
            '%Y-%m-%d',
            '%Y/%m/%d',
            '%m/%d/%Y %H:%M:%S',
            '%m-%d-%Y %H:%M:%S',
            '%d/%m/%Y %H:%M:%S',
            '%d-%m-%Y %H:%M:%S'
        ]
        
        for fmt in datetime_formats:
            try:
                dt = pd.to_datetime(timestamp_str, format=fmt)
                # 转换为毫秒时间戳
                return int(dt.timestamp() * 1000)
            except:
                continue
        
        # 如果上述格式都失败，尝试pandas的自动解析
        dt = pd.to_datetime(timestamp_str)
        return int(dt.timestamp() * 1000)
        
    except Exception as e:
        raise ValueError(f"无法解析时间戳 '{timestamp_str}': {e}")

def create_timeseries_from_csv_columns(session, csv_file_path, selected_columns):
    """根据选定的CSV列创建时间序列"""
    try:
        # 读取CSV文件获取列名
        df = pd.read_csv(csv_file_path)
        all_columns = df.columns.tolist()
        print(f"✓ 检测到CSV列名: {all_columns}")
        print(f"✓ 选择导入的列: {selected_columns}")
        
        # 检查并创建存储组
        try:
            session.set_storage_group("root.noise_data")
            print("✓ 存储组创建成功")
        except Exception as e:
            if "already been created" in str(e):
                print("✓ 存储组已存在，跳过创建")
            else:
                raise e
        
        # 只为选定的列创建时间序列（跳过date列）
        created_count = 0
        for col in selected_columns:
            if col.lower() == 'date' or col not in all_columns:
                continue  # 跳过date列和不存在的列
                
            # 清理列名
            clean_col = clean_column_name(col)
            
            # 创建主要数据时间序列
            timeseries_path = f"root.noise_data.{clean_col}.value"
            try:
                session.create_time_series(
                    timeseries_path,
                    TSDataType.FLOAT, 
                    TSEncoding.RLE, 
                    Compressor.SNAPPY
                )
                print(f"✓ 创建时间序列: {timeseries_path}")
                created_count += 1
            except Exception as e:
                if "already exists" in str(e) or "already exist" in str(e):
                    print(f"✓ 时间序列已存在: {timeseries_path}")
                    created_count += 1
                else:
                    print(f"✗ 创建时间序列失败 {timeseries_path}: {e}")
            
            # 创建异常标志时间序列
            stat_flag_path = f"root.noise_data.{clean_col}.Statistical_ZScore"
            ml_flag_path = f"root.noise_data.{clean_col}.ML_IsolationForest"
            
            # 创建统计方法异常标志时间序列
            try:
                session.create_time_series(
                    stat_flag_path,
                    TSDataType.INT32,
                    TSEncoding.PLAIN,
                    Compressor.SNAPPY
                )
                print(f"✓ 创建异常标志时间序列: {stat_flag_path}")
            except Exception as e:
                if "already exists" in str(e) or "already exist" in str(e):
                    print(f"✓ 异常标志时间序列已存在: {stat_flag_path}")
                else:
                    print(f"✗ 创建异常标志时间序列失败 {stat_flag_path}: {e}")
            
            # 创建机器学习异常标志时间序列
            try:
                session.create_time_series(
                    ml_flag_path,
                    TSDataType.INT32,
                    TSEncoding.PLAIN,
                    Compressor.SNAPPY
                )
                print(f"✓ 创建异常标志时间序列: {ml_flag_path}")
            except Exception as e:
                if "already exists" in str(e) or "already exist" in str(e):
                    print(f"✓ 异常标志时间序列已存在: {ml_flag_path}")
                else:
                    print(f"✗ 创建异常标志时间序列失败 {ml_flag_path}: {e}")
            
            # 创建清洗后数据时间序列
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
                    print(f"✗ 创建清洗数据时间序列失败 {cleaned_path}: {e}")
        
        print(f"✓ 共创建/确认了 {created_count} 个时间序列及其相关序列")
        return created_count
        
    except Exception as e:
        print(f"创建时间序列时出错: {e}")
        raise e

def create_session():
    """创建新的IoTDB会话"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            session = Session("127.0.0.1", 6667, "root", "root")
            session.open()
            return session
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"创建会话失败，重试中... ({attempt + 1}/{max_retries}): {e}")
                time.sleep(1)
            else:
                print(f"创建会话最终失败: {e}")
                return None

def insert_batch_data(batch_data, batch_num):
    """插入一批数据的工作函数 - 同时插入原始数据和异常标志"""
    session = None
    success_count = 0
    
    try:
        # 为每个批次创建独立的会话
        session = create_session()
        if session is None:
            print(f"✗ 批次 {batch_num}: 无法创建会话")
            return 0
        
        print(f"批次 {batch_num}: 开始处理 {len(batch_data)} 条记录")
        
        for i, data in enumerate(batch_data):
            device_id, timestamp, measurements, data_types, values = data
            try:
                # 插入原始数据
                session.insert_record(device_id, timestamp, measurements, data_types, values)
                
                # 插入异常标志 - 使用更直接的方法
                try:
                    # 插入统计方法异常标志
                    session.insert_record(device_id, timestamp, ["Statistical_ZScore"], [TSDataType.INT32], [0])
                except Exception as flag_e:
                    if i < 3:
                        print(f"  统计标志插入失败: {flag_e}")
                
                try:
                    # 插入机器学习异常标志
                    session.insert_record(device_id, timestamp, ["ML_IsolationForest"], [TSDataType.INT32], [0])
                except Exception as flag_e:
                    if i < 3:
                        print(f"  ML标志插入失败: {flag_e}")
                
                success_count += 1
            except Exception as e:
                print(f"✗ 批次 {batch_num} 第{i+1}条记录插入失败: {e}")
                if i < 3:  # 只打印前3个错误的详细信息
                    print(f"  失败记录: 设备={device_id}, 时间={timestamp}, 测量点={measurements}, 值={values}")
        
        print(f"批次 {batch_num}: 完成，成功插入 {success_count}/{len(batch_data)} 条记录")
                
    except Exception as e:
        print(f"✗ 批次 {batch_num} 处理失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if session:
            try:
                session.close()
            except:
                pass  # 忽略关闭时的错误
                
    return success_count

def insert_batch_data_serial(session, batch_data, batch_num):
    """
    串行插入一批数据（使用主会话）- 同时插入原始数据和异常标志
    """
    success_count = 0
    
    try:
        print(f"批次 {batch_num}: 开始处理 {len(batch_data)} 条记录")
        
        for i, data in enumerate(batch_data):
            device_id, timestamp, measurements, data_types, values = data
            try:
                # 插入原始数据
                session.insert_record(device_id, timestamp, measurements, data_types, values)
                
                # 插入异常标志 - 使用更直接的方法
                try:
                    # 插入统计方法异常标志
                    session.insert_record(device_id, timestamp, ["Statistical_ZScore"], [TSDataType.INT32], [0])
                except Exception as flag_e:
                    if i < 3:
                        print(f"  统计标志插入失败: {flag_e}")
                
                try:
                    # 插入机器学习异常标志
                    session.insert_record(device_id, timestamp, ["ML_IsolationForest"], [TSDataType.INT32], [0])
                except Exception as flag_e:
                    if i < 3:
                        print(f"  ML标志插入失败: {flag_e}")
                
                success_count += 1
            except Exception as e:
                print(f"✗ 批次 {batch_num} 第{i+1}条记录插入失败: {e}")
                if i < 3:  # 只打印前3个错误的详细信息
                    print(f"  失败记录: 设备={device_id}, 时间={timestamp}, 测量点={measurements}, 值={values}")
        
        print(f"批次 {batch_num}: 完成，成功插入 {success_count}/{len(batch_data)} 条记录")
                
    except Exception as e:
        print(f"✗ 批次 {batch_num} 处理失败: {e}")
        import traceback
        traceback.print_exc()
                
    return success_count

def parallel_import_data(session, csv_file_path, selected_columns, batch_size, max_workers, progress_callback=None):
    """
    并行导入CSV数据
    """
    try:
        # 读取CSV文件
        print(f"开始读取CSV文件: {csv_file_path}")
        df = pd.read_csv(csv_file_path)
        print(f"✓ CSV文件读取完成，共 {len(df)} 行数据")
        
        # 检查date列
        date_col = None
        for col in df.columns:
            if col.lower() == 'date':
                date_col = col
                break
        
        if date_col is None:
            raise ValueError("CSV文件中没有找到'date'列")
        
        print(f"✓ 使用日期列: {date_col}")
        
        # 检查时间戳格式
        sample_timestamp = df[date_col].iloc[0]
        print(f"✓ 时间戳样例: {sample_timestamp} (类型: {type(sample_timestamp)})")
        
        # 准备批量数据
        all_batch_data = []
        batch_records = []
        total_records = 0
        failed_records = 0
        
        print("准备数据批次...")
        
        for idx, row in df.iterrows():
            try:
                # 解析时间戳
                timestamp = parse_timestamp(row[date_col])
                
                # 为每个选定的列创建记录
                for col in selected_columns:
                    if col.lower() == 'date' or col not in df.columns:
                        continue
                    
                    # 获取数值
                    value = row[col]
                    if pd.isna(value):
                        continue  # 跳过NaN值
                    
                    # 清理列名作为设备ID
                    clean_col = clean_column_name(col)
                    device_id = f"root.noise_data.{clean_col}"
                    
                    measurements = ["value"]
                    data_types = [TSDataType.FLOAT]
                    values = [float(value)]
                    
                    batch_records.append((device_id, timestamp, measurements, data_types, values))
                    total_records += 1
                    
                    # 如果达到批次大小，加入批次列表
                    if len(batch_records) >= batch_size:
                        all_batch_data.append(batch_records.copy())
                        batch_records.clear()
                        
            except Exception as e:
                failed_records += 1
                if failed_records <= 5:  # 只打印前5个错误
                    print(f"处理第 {idx+1} 行数据时出错: {e}")
                continue
        
        # 处理最后一批数据
        if batch_records:
            all_batch_data.append(batch_records)
        
        if failed_records > 5:
            print(f"总共有 {failed_records} 行数据处理失败")
        
        print(f"✓ 数据准备完成，共 {len(all_batch_data)} 个批次，{total_records} 条记录")
        
        if total_records == 0:
            print("⚠️ 没有有效的数据记录可导入")
            return 0, 0
        
        if progress_callback:
            progress_callback(status=f'开始并行导入，共{len(all_batch_data)}个批次...', total=total_records)
        
        # 并行处理批次
        total_imported = 0
        completed_batches = 0
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有批次任务
            future_to_batch = {
                executor.submit(insert_batch_data, batch_data, i+1): i+1
                for i, batch_data in enumerate(all_batch_data)
            }
            
            # 收集结果
            for future in concurrent.futures.as_completed(future_to_batch):
                batch_num = future_to_batch[future]
                try:
                    imported_count = future.result()
                    total_imported += imported_count
                    completed_batches += 1
                    
                    # 更新进度
                    percentage = (completed_batches / len(all_batch_data)) * 100
                    if progress_callback:
                        progress_callback(
                            percentage=percentage,
                            processed=total_imported,
                            total=total_records,
                            batches=completed_batches,
                            status=f'并行导入中... 完成批次 {completed_batches}/{len(all_batch_data)}'
                        )
                    
                    print(f"批次 {batch_num} 完成，已导入 {imported_count} 条记录")
                    
                except Exception as e:
                    print(f"批次 {batch_num} 执行失败: {e}")
        
        print(f"✓ 并行导入完成，成功导入 {total_imported}/{total_records} 条记录")
        return total_imported, total_records
        
    except Exception as e:
        print(f"并行导入数据失败: {e}")
        raise e

def serial_import_data(session, csv_file_path, selected_columns, batch_size, progress_callback=None):
    """
    串行导入CSV数据
    """
    try:
        # 读取CSV文件
        print(f"开始读取CSV文件: {csv_file_path}")
        df = pd.read_csv(csv_file_path)
        print(f"✓ CSV文件读取完成，共 {len(df)} 行数据")
        
        # 检查date列
        date_col = None
        for col in df.columns:
            if col.lower() == 'date':
                date_col = col
                break
        
        if date_col is None:
            raise ValueError("CSV文件中没有找到'date'列")
        
        print(f"✓ 使用日期列: {date_col}")
        
        # 检查时间戳格式
        sample_timestamp = df[date_col].iloc[0]
        print(f"✓ 时间戳样例: {sample_timestamp} (类型: {type(sample_timestamp)})")
        
        # 准备数据
        total_records = 0
        total_imported = 0
        current_batch = []
        batch_count = 0
        failed_records = 0
        
        print("开始串行导入...")
        
        if progress_callback:
            progress_callback(status='开始串行导入...', total=len(df) * len(selected_columns))
        
        for idx, row in df.iterrows():
            try:
                # 解析时间戳
                timestamp = parse_timestamp(row[date_col])
                
                # 为每个选定的列创建记录
                for col in selected_columns:
                    if col.lower() == 'date' or col not in df.columns:
                        continue
                    
                    # 获取数值
                    value = row[col]
                    if pd.isna(value):
                        continue  # 跳过NaN值
                    
                    # 清理列名作为设备ID
                    clean_col = clean_column_name(col)
                    device_id = f"root.noise_data.{clean_col}"
                    
                    measurements = ["value"]
                    data_types = [TSDataType.FLOAT]
                    values = [float(value)]
                    
                    current_batch.append((device_id, timestamp, measurements, data_types, values))
                    total_records += 1
                    
                    # 如果达到批次大小，执行批量插入
                    if len(current_batch) >= batch_size:
                        imported_count = insert_batch_data_serial(session, current_batch, batch_count + 1)
                        total_imported += imported_count
                        batch_count += 1
                        current_batch.clear()
                        
                        # 更新进度
                        percentage = (total_imported / total_records) * 100 if total_records > 0 else 0
                        if progress_callback:
                            progress_callback(
                                percentage=percentage,
                                processed=total_imported,
                                total=total_records,
                                batches=batch_count,
                                status=f'串行导入中... 完成批次 {batch_count}'
                            )
                        
            except Exception as e:
                failed_records += 1
                if failed_records <= 5:  # 只打印前5个错误
                    print(f"处理第 {idx+1} 行数据时出错: {e}")
                continue
        
        # 处理最后一批数据
        if current_batch:
            imported_count = insert_batch_data_serial(session, current_batch, batch_count + 1)
            total_imported += imported_count
            batch_count += 1
        
        if failed_records > 5:
            print(f"总共有 {failed_records} 行数据处理失败")
        
        print(f"✓ 串行导入完成，成功导入 {total_imported}/{total_records} 条记录")
        return total_imported, total_records
        
    except Exception as e:
        print(f"串行导入数据失败: {e}")
        raise e

def import_csv_data_selective(session, csv_file_path, selected_columns, use_parallel=True, batch_size=2000, max_workers=4, progress_callback=None):
    """
    选择性导入CSV数据到IoTDB
    
    Args:
        session: IoTDB会话
        csv_file_path: CSV文件路径
        selected_columns: 选择导入的列名列表
        use_parallel: 是否使用并行导入
        batch_size: 批次大小
        max_workers: 最大工作线程数
        progress_callback: 进度回调函数
    
    Returns:
        (导入成功的记录数, 总记录数)
    """
    try:
        if use_parallel:
            total_imported, total_records = parallel_import_data(session, csv_file_path, selected_columns, batch_size, max_workers, progress_callback)
        else:
            total_imported, total_records = serial_import_data(session, csv_file_path, selected_columns, batch_size, progress_callback)
        
        # 数据导入完成，异常标志时间序列已同时创建并初始化
        print("✓ 数据导入完成，异常标志时间序列已同时创建并初始化")
        
        return total_imported, total_records
        
    except Exception as e:
        print(f"导入CSV数据失败: {e}")
        raise e

def delete_timeseries(session, delete_type="storage_group", path=None):
    """删除IoTDB中的时间序列"""
    try:
        if delete_type == "storage_group":
            # 删除整个存储组
            target_path = path if path else "root.noise_data"
            session.delete_storage_group(target_path)
            print(f"✓ 已删除存储组: {target_path}")
            
        elif delete_type == "device":
            # 删除整个设备（所有时间序列）
            target_path = path if path else "root.noise_data.sensor1.*"
            session.delete_timeseries(target_path)
            print(f"✓ 已删除设备下所有时间序列: {target_path}")
            
        elif delete_type == "timeseries":
            # 删除单个时间序列
            if not path:
                print("✗ 删除单个时间序列时必须指定path参数")
                return
            session.delete_timeseries(path)
            print(f"✓ 已删除时间序列: {path}")
            
        elif delete_type == "all_timeseries":
            # 删除存储组下所有时间序列但保留存储组
            target_path = path if path else "root.noise_data.**"
            session.delete_timeseries(target_path)
            print(f"✓ 已删除存储组下所有时间序列: {target_path}")
            
        else:
            print(f"✗ 不支持的删除类型: {delete_type}")
            
    except Exception as e:
        print(f"✗ 删除操作失败: {e}")

def main():
    """主函数"""
    # 测试连接
    session = test_connection()
    if session is None:
        return
    
    try:
        csv_file_path = "DatawithNoise.csv"
        
        # 可选：删除已有数据（取消注释下面的代码行来启用）
        print("正在删除已有数据...")
        delete_timeseries(session, "storage_group")  # 删除整个存储组
        
        # 根据CSV列名动态创建时间序列
        create_timeseries_from_csv_columns(session, csv_file_path, ["PT_8313A_AV_0"])
        
        # 导入CSV数据（可以选择并行或串行）
        # 降低并发数和批次大小以提高稳定性
        import_csv_data_selective(session, csv_file_path, ["PT_8313A_AV_0"], use_parallel=True, batch_size=5000, max_workers=8)
        
        # 验证数据导入
        result = session.execute_query_statement("SELECT * FROM root.noise_data.** LIMIT 10")
        print("\n前10条导入的数据:")
        while result.has_next():
            print(result.next())
            
    except Exception as e:
        print(f"执行过程中出错: {e}")
    finally:
        session.close()
        print("✓ 连接已关闭")

if __name__ == "__main__":
    main()
