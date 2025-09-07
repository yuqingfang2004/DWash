import pandas as pd
import numpy as np
from pathlib import Path
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import time

from database.connection import get_session
from database.operations import IoTDBOperations
from config.settings import Config
from iotdb.utils.IoTDBConstants import TSDataType, TSEncoding, Compressor

class DataManagerService:
    """数据管理服务类"""
    
    def __init__(self):
        self.db_ops = IoTDBOperations()
        self.progress_lock = threading.Lock()
        self.import_progress = {
            'is_importing': False,
            'percentage': 0,
            'processed_records': 0,
            'total_records': 0,
            'completed_batches': 0,
            'total_batches': 0,
            'status': '未开始',
            'start_time': None
        }
    
    def update_progress(self, **kwargs):
        """更新导入进度"""
        with self.progress_lock:
            for key, value in kwargs.items():
                if key in self.import_progress and value is not None:
                    self.import_progress[key] = value
    
    def get_progress(self):
        """获取导入进度"""
        with self.progress_lock:
            return self.import_progress.copy()
    
    def clean_column_name(self, col_name):
        """清理列名，替换特殊字符"""
        # 替换特殊字符
        special_chars = [' ', '-', '.', '#', '(', ')', '[', ']', '/', '\\', 
                        ':', ';', ',', '=', '+', '&', '%', '$', '@', '!', 
                        '?', '<', '>', '|', '{', '}', '"', "'"]
        
        clean_col = str(col_name)
        for char in special_chars:
            clean_col = clean_col.replace(char, '_')
        
        # 移除连续的下划线
        while '__' in clean_col:
            clean_col = clean_col.replace('__', '_')
        clean_col = clean_col.strip('_')
        
        # 确保名称以字母或数字开头
        if clean_col and not clean_col[0].isalnum():
            clean_col = 'device_' + clean_col
        
        return clean_col or 'unknown_device'
    
    def parse_timestamp(self, timestamp_str):
        """解析时间戳，支持多种格式"""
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
                    return int(dt.timestamp() * 1000)
                except:
                    continue
            
            # 使用pandas自动解析
            dt = pd.to_datetime(timestamp_str)
            return int(dt.timestamp() * 1000)
            
        except Exception as e:
            raise ValueError(f"无法解析时间戳 '{timestamp_str}': {e}")
    
    def analyze_csv_file(self, file_path):
        """分析CSV文件结构"""
        try:
            # 先读取少量数据获取列名和基本信息
            df_sample = pd.read_csv(file_path, nrows=100)
            columns = df_sample.columns.tolist()
            
            # 获取总行数
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    row_count = sum(1 for line in f) - 1  # 减去标题行
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='gbk') as f:
                    row_count = sum(1 for line in f) - 1
            
            # 分离date列和数据列
            date_columns = [col for col in columns if col.lower() == 'date']
            data_columns = [col for col in columns if col.lower() != 'date']
            
            return {
                'columns': columns,
                'row_count': row_count,
                'date_columns': date_columns,
                'data_columns': data_columns,
                'total_columns': len(columns),
                'file_size_mb': round(Path(file_path).stat().st_size / (1024*1024), 2)
            }
            
        except Exception as e:
            raise ValueError(f"分析CSV文件失败: {e}")
    
    def create_timeseries_for_columns(self, csv_file_path, selected_columns):
        """为选定的CSV列创建时间序列"""
        try:
            file_info = self.analyze_csv_file(csv_file_path)
            all_columns = file_info['columns']
            
            print(f"✓ 检测到CSV列名: {all_columns}")
            print(f"✓ 选择导入的列: {selected_columns}")
            
            # 创建存储组
            storage_group_created = self.db_ops.create_storage_group(Config.IOTDB_STORAGE_GROUP)
            if storage_group_created:
                print("✓ 存储组创建/确认成功")
            
            created_count = 0
            
            # 为选定的列创建时间序列（跳过date列）
            for col in selected_columns:
                if col.lower() == 'date' or col not in all_columns:
                    continue
                
                clean_col = self.clean_column_name(col)
                
                # 创建主要数据时间序列
                timeseries_path = f"{Config.IOTDB_STORAGE_GROUP}.{clean_col}.value"
                if self.db_ops.create_timeseries(timeseries_path, TSDataType.FLOAT, TSEncoding.RLE, Compressor.SNAPPY):
                    print(f"✓ 创建时间序列: {timeseries_path}")
                    created_count += 1
                
                # 创建异常标志时间序列
                stat_flag_path = f"{Config.IOTDB_STORAGE_GROUP}.{clean_col}.Statistical_ZScore"
                ml_flag_path = f"{Config.IOTDB_STORAGE_GROUP}.{clean_col}.ML_IsolationForest"
                cleaned_path = f"{Config.IOTDB_STORAGE_GROUP}.{clean_col}.cleaned_value"
                
                self.db_ops.create_timeseries(stat_flag_path, TSDataType.INT32, TSEncoding.PLAIN, Compressor.SNAPPY)
                self.db_ops.create_timeseries(ml_flag_path, TSDataType.INT32, TSEncoding.PLAIN, Compressor.SNAPPY)
                self.db_ops.create_timeseries(cleaned_path, TSDataType.FLOAT, TSEncoding.RLE, Compressor.SNAPPY)
            
            print(f"✓ 共创建/确认了 {created_count} 个设备的时间序列")
            return created_count
            
        except Exception as e:
            print(f"创建时间序列时出错: {e}")
            raise e
    
    def import_csv_data(self, csv_file_path, selected_columns, use_parallel=True, 
                       batch_size=None, max_workers=None):
        """导入CSV数据到IoTDB"""
        batch_size = batch_size or Config.DEFAULT_BATCH_SIZE
        max_workers = max_workers or Config.DEFAULT_MAX_WORKERS
        
        try:
            if use_parallel:
                return self._parallel_import_data(csv_file_path, selected_columns, batch_size, max_workers)
            else:
                return self._serial_import_data(csv_file_path, selected_columns, batch_size)
        except Exception as e:
            print(f"导入CSV数据失败: {e}")
            raise e
    
    def _parallel_import_data(self, csv_file_path, selected_columns, batch_size, max_workers):
        """并行导入CSV数据"""
        print(f"开始读取CSV文件: {csv_file_path}")
        df = pd.read_csv(csv_file_path)
        print(f"✓ CSV文件读取完成，共 {len(df)} 行数据")
        
        # 检查date列
        date_col = self._find_date_column(df.columns)
        if date_col is None:
            raise ValueError("CSV文件中没有找到'date'列")
        
        print(f"✓ 使用日期列: {date_col}")
        
        # 准备批量数据
        all_batch_data = self._prepare_batch_data(df, selected_columns, date_col, batch_size)
        
        if not all_batch_data:
            print("⚠️ 没有有效的数据记录可导入")
            return 0, 0
        
        total_records = sum(len(batch) for batch in all_batch_data)
        
        # 更新进度状态
        with self.progress_lock:
            self.import_progress.update({
                'is_importing': True,
                'total_records': total_records,
                'total_batches': len(all_batch_data),
                'status': f'开始并行导入，共{len(all_batch_data)}个批次...',
                'start_time': datetime.now()
            })
        
        # 并行处理批次
        total_imported = 0
        completed_batches = 0
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有批次任务
            future_to_batch = {
                executor.submit(self._insert_batch_data, batch_data, i+1): i+1
                for i, batch_data in enumerate(all_batch_data)
            }
            
            # 收集结果
            for future in future_to_batch:
                try:
                    imported_count = future.result()
                    total_imported += imported_count
                    completed_batches += 1
                    
                    # 更新进度
                    percentage = (completed_batches / len(all_batch_data)) * 100
                    self.update_progress(
                        percentage=percentage,
                        processed=total_imported,
                        batches=completed_batches,
                        status=f'并行导入中... 完成批次 {completed_batches}/{len(all_batch_data)}'
                    )
                    
                except Exception as e:
                    print(f"批次执行失败: {e}")
        
        print(f"✓ 并行导入完成，成功导入 {total_imported}/{total_records} 条记录")
        return total_imported, total_records
    
    def _serial_import_data(self, csv_file_path, selected_columns, batch_size):
        """串行导入CSV数据"""
        print(f"开始读取CSV文件: {csv_file_path}")
        df = pd.read_csv(csv_file_path)
        print(f"✓ CSV文件读取完成，共 {len(df)} 行数据")
        
        # 检查date列
        date_col = self._find_date_column(df.columns)
        if date_col is None:
            raise ValueError("CSV文件中没有找到'date'列")
        
        session = get_session()
        if session is None:
            raise RuntimeError("无法创建数据库会话")
        
        try:
            total_imported = 0
            total_records = 0
            current_batch = []
            batch_count = 0
            
            with self.progress_lock:
                self.import_progress.update({
                    'is_importing': True,
                    'status': '开始串行导入...',
                    'start_time': datetime.now()
                })
            
            for idx, row in df.iterrows():
                try:
                    timestamp = self.parse_timestamp(row[date_col])
                    
                    for col in selected_columns:
                        if col.lower() == 'date' or col not in df.columns:
                            continue
                        
                        value = row[col]
                        if pd.isna(value):
                            continue
                        
                        clean_col = self.clean_column_name(col)
                        device_id = f"{Config.IOTDB_STORAGE_GROUP}.{clean_col}"
                        
                        measurements = ["value"]
                        data_types = [TSDataType.FLOAT]
                        values = [float(value)]
                        
                        current_batch.append((device_id, timestamp, measurements, data_types, values))
                        total_records += 1
                        
                        if len(current_batch) >= batch_size:
                            imported_count = self._insert_batch_data_serial(session, current_batch, batch_count + 1)
                            total_imported += imported_count
                            batch_count += 1
                            current_batch.clear()
                            
                            # 更新进度
                            percentage = (total_imported / total_records) * 100 if total_records > 0 else 0
                            self.update_progress(
                                percentage=percentage,
                                processed=total_imported,
                                total=total_records,
                                batches=batch_count,
                                status=f'串行导入中... 完成批次 {batch_count}'
                            )
                
                except Exception as e:
                    print(f"处理第 {idx+1} 行数据时出错: {e}")
                    continue
            
            # 处理最后一批数据
            if current_batch:
                imported_count = self._insert_batch_data_serial(session, current_batch, batch_count + 1)
                total_imported += imported_count
                batch_count += 1
            
            print(f"✓ 串行导入完成，成功导入 {total_imported}/{total_records} 条记录")
            return total_imported, total_records
            
        finally:
            session.close()
    
    def _find_date_column(self, columns):
        """查找日期列"""
        for col in columns:
            if col.lower() == 'date':
                return col
        return None
    
    def _prepare_batch_data(self, df, selected_columns, date_col, batch_size):
        """准备批量数据"""
        all_batch_data = []
        batch_records = []
        failed_records = 0
        
        for idx, row in df.iterrows():
            try:
                timestamp = self.parse_timestamp(row[date_col])
                
                for col in selected_columns:
                    if col.lower() == 'date' or col not in df.columns:
                        continue
                    
                    value = row[col]
                    if pd.isna(value):
                        continue
                    
                    clean_col = self.clean_column_name(col)
                    device_id = f"{Config.IOTDB_STORAGE_GROUP}.{clean_col}"
                    
                    measurements = ["value"]
                    data_types = [TSDataType.FLOAT]
                    values = [float(value)]
                    
                    batch_records.append((device_id, timestamp, measurements, data_types, values))
                    
                    if len(batch_records) >= batch_size:
                        all_batch_data.append(batch_records.copy())
                        batch_records.clear()
                        
            except Exception as e:
                failed_records += 1
                if failed_records <= 5:
                    print(f"处理第 {idx+1} 行数据时出错: {e}")
                continue
        
        # 处理最后一批数据
        if batch_records:
            all_batch_data.append(batch_records)
        
        if failed_records > 5:
            print(f"总共有 {failed_records} 行数据处理失败")
        
        return all_batch_data
    
    def _insert_batch_data(self, batch_data, batch_num):
        """插入一批数据（并行）"""
        session = get_session()
        if session is None:
            print(f"✗ 批次 {batch_num}: 无法创建会话")
            return 0
        
        try:
            return self._insert_batch_data_serial(session, batch_data, batch_num)
        finally:
            session.close()
    
    def _insert_batch_data_serial(self, session, batch_data, batch_num):
        """插入一批数据（串行）"""
        success_count = 0
        
        try:
            for i, data in enumerate(batch_data):
                device_id, timestamp, measurements, data_types, values = data
                try:
                    # 插入原始数据
                    session.insert_record(device_id, timestamp, measurements, data_types, values)
                    
                    # 插入异常标志
                    try:
                        session.insert_record(device_id, timestamp, ["Statistical_ZScore"], [TSDataType.INT32], [0])
                        session.insert_record(device_id, timestamp, ["ML_IsolationForest"], [TSDataType.INT32], [0])
                    except Exception as flag_e:
                        if i < 3:
                            print(f"  异常标志插入失败: {flag_e}")
                    
                    success_count += 1
                except Exception as e:
                    if i < 3:
                        print(f"✗ 批次 {batch_num} 第{i+1}条记录插入失败: {e}")
            
            if batch_num <= 5 or batch_num % 10 == 0:
                print(f"批次 {batch_num}: 完成，成功插入 {success_count}/{len(batch_data)} 条记录")
                
        except Exception as e:
            print(f"✗ 批次 {batch_num} 处理失败: {e}")
                
        return success_count
    
    def delete_data(self, delete_type="storage_group", path=None):
        """删除IoTDB中的数据"""
        try:
            if delete_type == "storage_group":
                target_path = path or Config.IOTDB_STORAGE_GROUP
                return self.db_ops.delete_storage_group(target_path)
            elif delete_type == "timeseries":
                if not path:
                    print("✗ 删除时间序列时必须指定path参数")
                    return False
                return self.db_ops.delete_timeseries(path)
            else:
                print(f"✗ 不支持的删除类型: {delete_type}")
                return False
                
        except Exception as e:
            print(f"✗ 删除操作失败: {e}")
            return False

# 全局数据管理服务实例
data_manager_service = DataManagerService()
