.PHONY: install dev test clean format lint help

help:  ## 显示帮助信息
	@echo "IoTDB AI Toolkit - 开发命令"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## 安装包
	pip install -e .

dev:  ## 安装开发依赖
	pip install -e ".[dev]"

test:  ## 运行测试
	pytest tests/ -v

clean:  ## 清理生成的文件
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/

format:  ## 格式化代码
	black iotdb_ai/ examples/ tests/

lint:  ## 代码检查
	flake8 iotdb_ai/ --max-line-length=100 --extend-ignore=E203,W503
	@echo "✓ 代码检查通过"

build:  ## 构建分发包
	python setup.py sdist bdist_wheel

upload-test:  ## 上传到 TestPyPI
	twine upload --repository testpypi dist/*

upload:  ## 上传到 PyPI
	twine upload dist/*

