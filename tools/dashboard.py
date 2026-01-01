#!/usr/bin/env python3
"""
SGLang Benchmark Dashboard - 交互式结果查看器

用法:
    pip install streamlit pandas
    streamlit run tools/dashboard.py
    
    # 或者指定端口
    streamlit run tools/dashboard.py --server.port 8501
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_all_metadata(results_dir: Path) -> list:
    """加载所有 metadata"""
    metadata_list = []
    
    for run_dir in results_dir.iterdir():
        if not run_dir.is_dir():
            continue
        metadata_path = run_dir / "metadata.yaml"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = yaml.safe_load(f)
                metadata_list.append(metadata)
    
    return metadata_list


def flatten_metadata(metadata: dict) -> dict:
    """展平 metadata 为单层字典"""
    flat = {}
    
    # 基本信息
    flat['Run ID'] = metadata.get('run_id', '')
    flat['Parsed At'] = metadata.get('parsed_at', '')
    
    # 配置信息
    config = metadata.get('config', {})
    flat['Name'] = config.get('name', '')
    flat['Model'] = config.get('served_name', '') or Path(config.get('model_path', '')).name[:30]
    
    # 并行配置
    flat['TP'] = config.get('tensor_parallel_size', 1)
    flat['DP'] = config.get('data_parallel_size', 1)
    flat['EP'] = config.get('expert_parallel_size', 1)
    flat['PP'] = config.get('pp_size', 1)
    
    # 推测解码
    flat['Spec Algo'] = config.get('speculative_algorithm', '') or 'None'
    flat['Spec V2'] = config.get('enable_spec_v2', False)
    flat['Spec Steps'] = config.get('speculative_num_steps', 0)
    flat['Spec Draft Tokens'] = config.get('speculative_num_draft_tokens', 0)
    
    # 其他配置
    flat['Chunked Prefill'] = config.get('chunked_prefill_size', 0)
    flat['Disable Radix'] = config.get('disable_radix_cache', False)
    flat['Attention Backend'] = config.get('attention_backend', '')
    flat['DP Attention'] = config.get('enable_dp_attention', False)
    flat['Quantization'] = config.get('quantization', '')
    flat['KV Cache Dtype'] = config.get('kv_cache_dtype', '')
    flat['MoE Backend'] = config.get('moe_runner_backend', '')
    
    # Benchmark
    flat['Benchmark'] = config.get('benchmark_type', '')
    
    # Server 统计
    stats = metadata.get('server_stats', {})
    flat['Prefill Count'] = stats.get('prefill_count', 0)
    flat['Decode Count'] = stats.get('decode_count', 0)
    
    # Prefill 统计
    prefill = stats.get('prefill', {})
    flat['PF New Token (avg)'] = prefill.get('new_token', {}).get('avg', None)
    flat['PF Token Usage (avg)'] = prefill.get('token_usage', {}).get('avg', None)
    flat['PF Running Req (avg)'] = prefill.get('running_req', {}).get('avg', None)
    flat['PF Running Req (max)'] = prefill.get('running_req', {}).get('max', None)
    flat['PF Queue Req (avg)'] = prefill.get('queue_req', {}).get('avg', None)
    flat['PF Queue Req (max)'] = prefill.get('queue_req', {}).get('max', None)
    
    # Decode 统计
    decode = stats.get('decode', {})
    flat['Accept Len (avg)'] = decode.get('accept_len', {}).get('avg', None)
    flat['Accept Len (max)'] = decode.get('accept_len', {}).get('max', None)
    flat['Accept Len (min)'] = decode.get('accept_len', {}).get('min', None)
    flat['Accept Rate (avg)'] = decode.get('accept_rate', {}).get('avg', None)
    flat['Throughput (avg)'] = decode.get('gen_throughput', {}).get('avg', None)
    flat['Throughput (max)'] = decode.get('gen_throughput', {}).get('max', None)
    flat['Throughput (min)'] = decode.get('gen_throughput', {}).get('min', None)
    flat['DC Running Req (avg)'] = decode.get('running_req', {}).get('avg', None)
    flat['DC Token Usage (avg)'] = decode.get('token_usage', {}).get('avg', None)
    
    return flat


def create_dataframe(metadata_list: list) -> pd.DataFrame:
    """创建 DataFrame"""
    if not metadata_list:
        return pd.DataFrame()
    
    data = [flatten_metadata(m) for m in metadata_list]
    df = pd.DataFrame(data)
    
    # 按 Run ID 排序（时间戳在前所以自然排序就是时间顺序）
    df = df.sort_values('Run ID', ascending=False)
    
    return df


def main():
    st.set_page_config(
        page_title="SGLang Benchmark Dashboard",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 SGLang Benchmark Dashboard")
    
    # 加载数据
    results_dir = PROJECT_ROOT / "results"
    
    if not results_dir.exists():
        st.error(f"Results directory not found: {results_dir}")
        return
    
    metadata_list = load_all_metadata(results_dir)
    
    if not metadata_list:
        st.warning("No metadata found. Please run `python tools/parse_logs.py` first.")
        return
    
    df = create_dataframe(metadata_list)
    
    # 侧边栏筛选器
    st.sidebar.header("🔍 Filters")
    
    # 只显示有 decode 数据的
    has_decode = st.sidebar.checkbox("Only show runs with decode data", value=False)
    if has_decode:
        df = df[df['Decode Count'] > 0]
    
    # TP 筛选
    tp_values = sorted(df['TP'].unique())
    selected_tp = st.sidebar.multiselect("Tensor Parallel (TP)", tp_values, default=tp_values)
    df = df[df['TP'].isin(selected_tp)]
    
    # DP 筛选
    dp_values = sorted(df['DP'].unique())
    selected_dp = st.sidebar.multiselect("Data Parallel (DP)", dp_values, default=dp_values)
    df = df[df['DP'].isin(selected_dp)]
    
    # EP 筛选
    ep_values = sorted(df['EP'].unique())
    selected_ep = st.sidebar.multiselect("Expert Parallel (EP)", ep_values, default=ep_values)
    df = df[df['EP'].isin(selected_ep)]
    
    # Spec Algo 筛选
    spec_values = df['Spec Algo'].unique().tolist()
    selected_spec = st.sidebar.multiselect("Speculative Algorithm", spec_values, default=spec_values)
    df = df[df['Spec Algo'].isin(selected_spec)]
    
    # Chunked Prefill 筛选
    chunked_values = sorted(df['Chunked Prefill'].unique())
    selected_chunked = st.sidebar.multiselect("Chunked Prefill Size", chunked_values, default=chunked_values)
    df = df[df['Chunked Prefill'].isin(selected_chunked)]
    
    # 显示统计
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Showing {len(df)} / {len(metadata_list)} runs**")
    
    # 主要内容
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Runs", len(df))
    with col2:
        avg_throughput = df['Throughput (avg)'].mean()
        st.metric("Avg Throughput", f"{avg_throughput:.1f}" if pd.notna(avg_throughput) else "N/A")
    with col3:
        avg_accept_len = df['Accept Len (avg)'].mean()
        st.metric("Avg Accept Len", f"{avg_accept_len:.2f}" if pd.notna(avg_accept_len) else "N/A")
    with col4:
        total_decodes = df['Decode Count'].sum()
        st.metric("Total Decode Batches", f"{total_decodes:,}")
    
    st.markdown("---")
    
    # 选择要显示的列
    st.subheader("📋 Results Table")
    
    # 默认显示的列
    default_columns = [
        'Run ID', 'Name', 'TP', 'DP', 'EP', 
        'Spec Algo', 'Spec V2', 'Chunked Prefill',
        'Accept Len (avg)', 'Accept Rate (avg)', 'Throughput (avg)',
        'Decode Count', 'Prefill Count'
    ]
    
    available_columns = df.columns.tolist()
    selected_columns = st.multiselect(
        "Select columns to display",
        available_columns,
        default=[c for c in default_columns if c in available_columns]
    )
    
    if selected_columns:
        # 显示可筛选、可排序的数据表
        st.dataframe(
            df[selected_columns],
            use_container_width=True,
            height=600
        )
    
    # 下载按钮
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="benchmark_results.csv",
            mime="text/csv"
        )
    
    with col2:
        json_str = df.to_json(orient='records', indent=2)
        st.download_button(
            label="📥 Download JSON",
            data=json_str,
            file_name="benchmark_results.json",
            mime="application/json"
        )
    
    # 详细视图
    st.markdown("---")
    st.subheader("🔎 Detailed View")
    
    selected_run = st.selectbox("Select a run to view details", df['Run ID'].tolist())
    
    if selected_run:
        run_data = df[df['Run ID'] == selected_run].iloc[0].to_dict()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Configuration**")
            config_keys = ['Name', 'Model', 'TP', 'DP', 'EP', 'PP', 
                          'Spec Algo', 'Spec V2', 'Spec Steps', 'Spec Draft Tokens',
                          'Chunked Prefill', 'Disable Radix', 
                          'Attention Backend', 'DP Attention',
                          'Quantization', 'KV Cache Dtype', 'MoE Backend', 'Benchmark']
            for key in config_keys:
                if key in run_data:
                    st.text(f"{key}: {run_data[key]}")
        
        with col2:
            st.markdown("**Performance Metrics**")
            perf_keys = ['Prefill Count', 'Decode Count',
                        'Accept Len (avg)', 'Accept Len (max)', 'Accept Len (min)',
                        'Accept Rate (avg)', 
                        'Throughput (avg)', 'Throughput (max)', 'Throughput (min)',
                        'PF New Token (avg)', 'PF Token Usage (avg)',
                        'DC Running Req (avg)', 'DC Token Usage (avg)']
            for key in perf_keys:
                if key in run_data and run_data[key] is not None:
                    val = run_data[key]
                    if isinstance(val, float):
                        st.text(f"{key}: {val:.4f}")
                    else:
                        st.text(f"{key}: {val}")


if __name__ == "__main__":
    main()

