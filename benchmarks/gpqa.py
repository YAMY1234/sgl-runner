"""
GPQA Benchmark

Graduate-level Google-proof Q&A 评测
"""

from pathlib import Path
from typing import List

from .base import BaseBenchmark


class GPQABenchmark(BaseBenchmark):
    """GPQA 科学问答评测"""
    
    name = "gpqa"
    description = "GPQA - 研究生级别科学问答评测 (Diamond 子集)"
    
    def build_command(self) -> str:
        """构建 GPQA 命令"""
        host = self.get_config_value('host', '127.0.0.1')
        port = self.get_config_value('port', 30000)
        model = self.get_config_value('model', '')
        
        cmd_parts = [
            "python", "-m", "sglang.test.run_eval",
            "--eval-name", "gpqa",
            "--host", str(host),
            "--port", str(port),
        ]
        
        if model:
            cmd_parts.extend(["--model", str(model)])
        
        # 可选参数
        optional_params = {
            'num_threads': '--num-threads',
            'num_examples': '--num-examples',
            'max_tokens': '--max-tokens',
            'temperature': '--temperature',
            'repeat': '--repeat',
        }
        
        for config_key, cli_flag in optional_params.items():
            value = self.get_config_value(config_key)
            if value is not None:
                cmd_parts.extend([cli_flag, str(value)])
        
        return " ".join(cmd_parts)
    
    def get_output_files(self) -> List[Path]:
        """输出在 /tmp 目录"""
        model = self.get_config_value('model', '')
        if not model:
            return []
        
        model_safe = model.replace('/', '_')
        
        output_files = []
        for ext in ['.html', '.json']:
            path = Path(f"/tmp/gpqa_{model_safe}{ext}")
            if path.exists():
                output_files.append(path)
        
        return output_files
    
    @classmethod
    def get_config_schema(cls):
        schema = super().get_config_schema()
        schema.update({
            "model": {"type": "string", "required": True, "description": "模型名称"},
            "num_threads": {"type": "int", "default": 512, "description": "并发线程数"},
            "num_examples": {"type": "int", "description": "测试问题数量"},
            "max_tokens": {"type": "int", "default": 2048, "description": "最大生成 token 数"},
            "temperature": {"type": "float", "default": 0.0, "description": "采样温度"},
            "repeat": {"type": "int", "default": 1, "description": "重复评测次数"},
        })
        return schema
