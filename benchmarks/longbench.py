"""
LongBench V2 Benchmark

用于评测长上下文理解能力
注意：sglang run_eval 的输出路径固定在 /tmp/{eval_name}_{model}.html 和 .json
"""

from pathlib import Path
from typing import List

from .base import BaseBenchmark


class LongBenchV2Benchmark(BaseBenchmark):
    """LongBench V2 评测"""
    
    name = "longbench_v2"
    description = "LongBench V2 - 长上下文理解能力评测"
    
    def build_command(self) -> str:
        """构建 LongBench V2 命令"""
        host = self.get_config_value('host', '127.0.0.1')
        port = self.get_config_value('port', 30000)
        model = self.get_config_value('model', '')
        
        cmd_parts = [
            "python", "-m", "sglang.test.run_eval",
            "--eval-name", "longbench_v2",
            "--host", str(host),
            "--port", str(port),
        ]
        
        if model:
            cmd_parts.extend(["--model", str(model)])
        
        # 可选参数
        optional_params = {
            'max_context_length': '--max-context-length',
            'min_context_length': '--min-context-length',
            'max_tokens': '--max-tokens',
            'num_threads': '--num-threads',
            'num_examples': '--num-examples',
            'dataset_path': '--dataset-path',
            'categories': '--categories',
            'temperature': '--temperature',
            'repeat': '--repeat',
        }
        
        for config_key, cli_flag in optional_params.items():
            value = self.get_config_value(config_key)
            if value is not None:
                cmd_parts.extend([cli_flag, str(value)])
        
        return " ".join(cmd_parts)
    
    def get_output_files(self) -> List[Path]:
        """
        sglang run_eval 输出固定在 /tmp 目录
        文件名格式: {eval_name}_{model_name_with_underscores}.html/.json
        """
        model = self.get_config_value('model', '')
        if not model:
            return []
        
        # sglang 会把 / 替换为 _
        model_safe = model.replace('/', '_')
        
        output_files = []
        for ext in ['.html', '.json']:
            path = Path(f"/tmp/longbench_v2_{model_safe}{ext}")
            if path.exists():
                output_files.append(path)
        
        return output_files
    
    @classmethod
    def get_config_schema(cls):
        schema = super().get_config_schema()
        schema.update({
            "model": {"type": "string", "required": True, "description": "模型名称"},
            "max_context_length": {"type": "int", "description": "最大上下文长度（字符）"},
            "min_context_length": {"type": "int", "description": "最小上下文长度（字符）"},
            "max_tokens": {"type": "int", "default": 2048, "description": "最大生成 token 数"},
            "num_threads": {"type": "int", "default": 512, "description": "并发线程数"},
            "num_examples": {"type": "int", "description": "测试样本数量 (用于快速测试)"},
            "dataset_path": {"type": "string", "default": "THUDM/LongBench-v2", "description": "数据集路径"},
            "categories": {"type": "string", "description": "逗号分隔的类别列表"},
            "temperature": {"type": "float", "default": 0.0, "description": "采样温度"},
            "repeat": {"type": "int", "default": 1, "description": "重复评测次数"},
        })
        return schema
