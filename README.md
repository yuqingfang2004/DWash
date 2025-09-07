# IoTDB数据清洗系统

一个基于Flask和IoTDB的时间序列数据清洗系统，提供数据导入、可视化、异常检测和数据清洗功能。

## 功能特性

- **数据导入**：支持CSV文件批量导入到IoTDB
- **数据可视化**：时间序列数据的交互式图表展示
- **异常检测**：结合统计方法和机器学习的异常检测
- **数据清洗**：基于异常检测结果的智能数据修复

## 项目结构

```
Demo/
├── api/                    # API接口层
│   ├── anomaly_api.py     # 异常检测API
│   ├── cleaning_api.py    # 数据清洗API
│   ├── device_api.py      # 设备数据API
│   ├── import_api.py      # 数据导入API
│   ├── detection_engine.py # 异常检测引擎
│   └── cleaning_engine.py  # 数据清洗引擎
├── core/                   # 核心业务逻辑
│   ├── anomaly_detection.py # 异常检测服务
│   └── data_cleaning.py    # 数据清洗服务
├── database/              # 数据库操作层
│   ├── connection.py      # 数据库连接管理
│   └── operations.py      # 数据库操作封装
├── config/                # 配置管理
│   └── settings.py        # 应用配置
├── utils/                 # 工具函数
│   └── data_utils.py      # 数据处理工具
├── templates/             # HTML模板
│   ├── index.html         # 数据导入页面
│   ├── visualization.html # 数据可视化页面
│   ├── anomaly_detection.html # 异常检测页面
│   └── data_cleaning.html # 数据清洗页面
├── uploads/               # 文件上传目录
├── app.py                 # Flask应用入口
├── data_manager.py        # 数据管理器（待重构）
├── detection_algorithms.py # 检测算法实现
├── requirements.txt       # 项目依赖
└── README.md             # 项目文档
```

## 安装和运行

### 环境要求

- Python 3.8+
- IoTDB 1.0+
- Flask 2.0+

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置IoTDB

确保IoTDB服务正在运行：
- 主机：127.0.0.1
- 端口：6667
- 用户名：root
- 密码：root

### 运行应用

```bash
python app.py
```

访问 http://localhost:5000

## 使用说明

### 1. 数据导入
1. 访问主页，选择CSV文件
2. 选择要导入的数据列
3. 配置导入参数（并行/串行模式）
4. 开始导入数据

### 2. 数据可视化
1. 选择要查看的设备
2. 调整显示窗口大小和位置
3. 查看时间序列图表和统计信息

### 3. 异常检测
1. 选择设备并分析数据特征
2. 配置检测参数（窗口大小、污染率等）
3. 启动全序列异常检测
4. 查看检测结果和统计信息

### 4. 数据清洗
1. 选择已完成异常检测的设备
2. 配置清洗参数（块大小、窗口大小等）
3. 启动数据清洗
4. 查看清洗前后对比效果

## 配置说明

主要配置项在 `config/settings.py` 中：

```python
# IoTDB连接配置
IOTDB_HOST = '127.0.0.1'
IOTDB_PORT = 6667
IOTDB_USERNAME = 'root'
IOTDB_PASSWORD = 'root'

# 数据处理配置
DEFAULT_BATCH_SIZE = 2000
DEFAULT_CHUNK_SIZE = 5000
DEFAULT_WINDOW_SIZE = 100
```

## API接口

### 数据导入
- `POST /upload` - 上传CSV文件
- `POST /import_data` - 导入数据
- `GET /import_progress` - 获取导入进度

### 数据查询
- `GET /get_devices` - 获取设备列表
- `POST /get_device_data` - 获取设备数据
- `POST /get_sliding_window_data` - 获取滑动窗口数据

### 异常检测
- `POST /analyze_data_characteristics` - 分析数据特征
- `POST /start_full_sequence_detection` - 启动异常检测
- `GET /get_detection_progress` - 获取检测进度
- `POST /get_detection_results_window` - 获取检测结果

### 数据清洗
- `POST /start_data_cleaning` - 启动数据清洗
- `GET /get_cleaning_progress` - 获取清洗进度
- `POST /get_cleaning_comparison` - 获取清洗对比数据

## 开发说明

### 添加新功能
1. 在 `core/` 目录添加业务逻辑
2. 在 `api/` 目录添加API接口
3. 在 `templates/` 目录添加前端页面
4. 更新路由配置

### 数据库操作
使用 `database/operations.py` 中的 `IoTDBOperations` 类进行数据库操作。

### 配置管理
在 `config/settings.py` 中添加新的配置项。

## 注意事项

1. 确保IoTDB服务正常运行
2. 大文件上传可能需要较长时间
3. 异常检测和数据清洗是耗时操作，建议合理设置参数
4. 生产环境请修改默认密钥和数据库连接配置

## 故障排除

### 常见问题

1. **IoTDB连接失败**
   - 检查IoTDB服务是否运行
   - 验证连接参数是否正确

2. **文件上传失败**
   - 检查文件大小是否超过100MB限制
   - 确保uploads目录存在且可写

3. **内存不足**
   - 减小批次大小和块大小
   - 降低并发线程数

## 许可证

MIT License
