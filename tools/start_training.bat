@echo off
echo 激活虚拟环境并开始训练...
echo ========================================
call venv\Scripts\activate.bat
set KMP_DUPLICATE_LIB_OK=TRUE
python agent_baseline.py
echo ========================================
echo 训练完成！数据已保存到 experiments/baseline/
pause
