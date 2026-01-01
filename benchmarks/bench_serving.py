"""
Bench Serving Benchmark

服务性能压力测试 - 测试吞吐量和延迟
支持 --output-file 参数直接设置输出路径
"""

from pathlib import Path
from typing import List

from .base import BaseBenchmark


class BenchServingBenchmark(BaseBenchmark):
    """服务性能压力测试"""
    
    name = "bench_serving"
    description = "Bench Serving - 服务性能压力测试 (吞吐量、延迟)"
    
    def __init__(self, config: dict, run_dir: Path, dry_run: bool = False):
        super().__init__(config, run_dir, dry_run)
        # 设置默认输出文件路径
        self._output_file = self.output_dir / "bench_serving_results.json"
    
    def build_command(self) -> str:
        """构建 bench_serving 命令"""
        host = self.get_config_value('host', '127.0.0.1')
        port = self.get_config_value('port', 30000)
        
        # 基础命令
        cmd_parts = [
            "python", "-m", "sglang.bench_serving",
            "--host", str(host),
            "--port", str(port),
        ]
        
        # 后端类型
        backend = self.get_config_value('backend', 'sglang')
        cmd_parts.extend(["--backend", backend])
        
        # 数据集配置
        dataset_name = self.get_config_value('dataset_name')
        dataset_path = self.get_config_value('dataset_path')
        
        if dataset_name:
            cmd_parts.extend(["--dataset-name", dataset_name])
        if dataset_path:
            cmd_parts.extend(["--dataset-path", dataset_path])
        
        # 随机生成模式参数
        if self.get_config_value('random', False) or not dataset_name:
            input_len = self.get_config_value('input_len', 1024)
            output_len = self.get_config_value('output_len', 256)
            cmd_parts.extend(["--random-input", str(input_len)])
            cmd_parts.extend(["--random-output", str(output_len)])
            
            random_range = self.get_config_value('random_range_ratio')
            if random_range is not None:
                cmd_parts.extend(["--random-range-ratio", str(random_range)])
        
        # 请求配置
        num_prompts = self.get_config_value('num_prompts', 100)
        cmd_parts.extend(["--num-prompts", str(num_prompts)])
        
        # 请求速率
        request_rate = self.get_config_value('request_rate')
        if request_rate is not None:
            cmd_parts.extend(["--request-rate", str(request_rate)])
        
        # 模型名称
        model = self.get_config_value('model')
        if model:
            cmd_parts.extend(["--model", model])
        
        # 输出文件 - 直接设置到 benchmark 输出目录
        output_file = self.get_config_value('output_file')
        if output_file:
            self._output_file = Path(output_file)
        cmd_parts.extend(["--output-file", str(self._output_file)])
        
        # 其他可选参数
        if self.get_config_value('disable_tqdm', False):
            cmd_parts.append("--disable-tqdm")
        
        if self.get_config_value('multi', False):
            cmd_parts.append("--multi")
        
        # Sharegpt 数据集特定参数
        sharegpt_output_len = self.get_config_value('sharegpt_output_len')
        if sharegpt_output_len is not None:
            cmd_parts.extend(["--sharegpt-output-len", str(sharegpt_output_len)])
        
        return " ".join(cmd_parts)
    
    def get_output_files(self) -> List[Path]:
        """输出文件已通过 --output-file 直接写入目标目录"""
        # 因为已经直接输出到目标目录，不需要额外收集
        return []
    
    @classmethod
    def get_config_schema(cls):
        schema = super().get_config_schema()
        schema.update({
            "backend": {"type": "string", "default": "sglang", "description": "后端类型"},
            "dataset_name": {"type": "string", "description": "数据集名称 (random/sharegpt 等)"},
            "dataset_path": {"type": "string", "description": "数据集路径"},
            "random": {"type": "bool", "default": False, "description": "使用随机生成数据"},
            "input_len": {"type": "int", "default": 1024, "description": "输入长度 (随机模式)"},
            "output_len": {"type": "int", "default": 256, "description": "输出长度 (随机模式)"},
            "random_range_ratio": {"type": "float", "description": "随机范围比例"},
            "num_prompts": {"type": "int", "default": 100, "description": "请求数量"},
            "request_rate": {"type": "float", "description": "请求速率 (QPS), 不设置则尽可能快"},
            "model": {"type": "string", "description": "模型名称"},
            "output_file": {"type": "string", "description": "自定义输出文件路径"},
            "disable_tqdm": {"type": "bool", "default": False, "description": "禁用进度条"},
            "multi": {"type": "bool", "default": False, "description": "多轮对话模式"},
            "sharegpt_output_len": {"type": "int", "description": "Sharegpt 输出长度"},
        })
        return schema
