# -*- coding: utf-8 -*-
"""
因子研究主流程 (Factor Pipeline)

串接构建→验证→筛选三个阶段，一键完成从因子类型到最终决策的全流程。

用法：
    from factor_pipeline import FactorPipeline

    pipe = FactorPipeline("动量")
    result = pipe.run()

    # 命令行
    python factor_pipeline.py 动量
    python factor_pipeline.py 波动率 --min-icir 0.2 --no-register

环境变量（在 .env 中设置）：
    API_KEY / BASE_URL / MODEL — LLM 调用参数
"""

import os
import sys
import json
from datetime import datetime
from typing import Optional, Dict, List

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
FACTOR_DATA_DIR = os.path.join(ROOT_DIR, "factor_data")

os.makedirs(FACTOR_DATA_DIR, exist_ok=True)


# ================================================================
# 1. FactorPipeline 类
# ================================================================

class FactorPipeline:
    """
    因子研究全流程管道

    构建 → 验证 → 筛选，三阶段串联。

    Attributes:
        alpha_type: 因子类型（动量、波动率、趋势...）
        build_result: factor_builder 构建结果
        validator: FactorValidator 实例
        screener: FactorScreener 实例
        screen_result: 筛选决策结果
        artifacts: 所有产出的文件列表
    """

    def __init__(
        self,
        alpha_type: str,
        model: str = None,
        api_base: str = None,
        api_key: str = None,
        stock_path: str = None,
        screen_rules: Dict = None,
        periods: List[int] = None,
        n_groups: int = 5,
        register: bool = True,
    ):
        """
        Args:
            alpha_type: 因子类型，如 "动量"、"波动率"、"趋势"、"成交量"、"反转"
            model: LLM 模型名
            api_base: API 地址
            api_key: API 密钥
            stock_path: 行情数据路径
            screen_rules: 自定义筛选规则
            periods: 验证周期，默认 [1, 5, 10]
            n_groups: 分层回测分组数
            register: 筛选通过后是否自动注册
        """
        self.alpha_type = alpha_type
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.stock_path = stock_path
        self.screen_rules = screen_rules or {}
        self.periods = periods or [1, 5, 10]
        self.n_groups = n_groups
        self.do_register = register

        # 阶段结果
        self.build_result: Dict = {}
        self.validator = None     # FactorValidator
        self.screener = None      # FactorScreener
        self.screen_result: Dict = {}

        # 产出文件追踪
        self.artifacts: List[str] = []

    def run(self, verbose: bool = True) -> Dict:
        """
        执行完整流程：构建 → 验证 → 筛选。

        Returns:
            {
                "success": bool,
                "alpha_type": str,
                "factor_name": str,
                "build": {...},
                "validation": {...},
                "screening": {...},
                "artifacts": [...],
                "pipeline_summary": str,
                "error": str,
            }
        """
        started_at = datetime.now()

        if verbose:
            self._print_banner("START")

        result = {
            "success": False,
            "alpha_type": self.alpha_type,
            "factor_name": "",
            "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "build": {},
            "validation": {},
            "screening": {},
            "artifacts": [],
            "pipeline_summary": "",
            "error": "",
        }

        # ---- Stage 1: Build ----
        if verbose:
            print("\n" + "=" * 60)
            print("  STAGE 1/3: 因子构建 (FactorBuilder)")
            print("=" * 60)

        try:
            from factor_builder import FactorBuilder

            builder = FactorBuilder(
                self.alpha_type,
                model=self.model,
                api_base=self.api_base,
                api_key=self.api_key,
            )
            self.build_result = builder.build(verbose=verbose)

            if not self.build_result.get("success"):
                result["error"] = f"构建失败: {self.build_result.get('error', 'unknown')}"
                if verbose:
                    print(f"\n[PIPELINE STOP] {result['error']}")
                self._finalize(result, verbose)
                return result

            result["factor_name"] = self.build_result["factor_name"]
            result["build"] = {
                "factor_name": self.build_result["factor_name"],
                "parquet_path": self.build_result["parquet_path"],
                "md_path": self.build_result["md_path"],
                "code_length": len(self.build_result.get("code", "")),
                "markdown_length": len(self.build_result.get("markdown", "")),
            }
            if self.build_result.get("parquet_path"):
                self.artifacts.append(self.build_result["parquet_path"])
            if self.build_result.get("md_path"):
                self.artifacts.append(self.build_result["md_path"])

        except Exception as e:
            result["error"] = f"构建阶段异常: {e}"
            if verbose:
                print(f"\n[PIPELINE STOP] {result['error']}")
            self._finalize(result, verbose)
            return result

        # ---- Stage 2: Validate ----
        if verbose:
            print("\n" + "=" * 60)
            print("  STAGE 2/3: 因子验证 (FactorValidator)")
            print("=" * 60)

        try:
            from factor_validator import FactorValidator

            parquet_path = self.build_result["parquet_path"]
            if not parquet_path or not os.path.exists(parquet_path):
                result["error"] = f"因子文件不存在: {parquet_path}"
                self._finalize(result, verbose)
                return result

            self.validator = FactorValidator(parquet_path, self.stock_path)
            self.validator.run(periods=self.periods, n_groups=self.n_groups, verbose=verbose)

            # 提取验证摘要
            ic_summary = {}
            for key, ic in sorted(self.validator.ic_result.items()):
                ic_summary[key] = {
                    "ic_mean": ic.get("ic_mean"),
                    "icir": ic.get("icir"),
                    "ic_positive_ratio": ic.get("ic_positive_ratio"),
                }

            gb_summary = {}
            for key, gr in sorted(self.validator.gb_result.items()):
                if not gr.empty:
                    cum = (1 + gr).cumprod().dropna(how="all")
                    if len(cum) > 0:
                        gb_summary[key] = {
                            f"G{i+1}": round(v, 4)
                            for i, v in enumerate(cum.iloc[-1].values)
                        }

            result["validation"] = {
                "ic_result": ic_summary,
                "grouped_returns": gb_summary,
            }
            if self.validator.ic_plot:
                self.artifacts.append(self.validator.ic_plot)
            if self.validator.gb_plot:
                self.artifacts.append(self.validator.gb_plot)

            # 保存验证报告
            v_report = self.validator.save_report()
            if v_report:
                self.artifacts.append(v_report)

        except Exception as e:
            result["error"] = f"验证阶段异常: {e}"
            if verbose:
                print(f"\n[PIPELINE STOP] {result['error']}")
            self._finalize(result, verbose)
            return result

        # ---- Stage 3: Screen ----
        if verbose:
            print("\n" + "=" * 60)
            print("  STAGE 3/3: 因子筛选 (FactorScreener)")
            print("=" * 60)

        try:
            from factor_screener import FactorScreener

            self.screener = FactorScreener.from_validator(
                self.validator,
                rules=self.screen_rules,
                alpha_type=self.alpha_type,
            )

            if self.do_register:
                self.screen_result = self.screener.screen_and_register(verbose=verbose)
            else:
                self.screen_result = self.screener.evaluate(verbose=verbose)

            result["screening"] = {
                "decision": self.screen_result.get("decision"),
                "score": self.screen_result.get("score"),
                "reason": self.screen_result.get("reason"),
                "registered": self.screen_result.get("registered", False),
                "checks": self.screen_result.get("checks", []),
            }

            # 保存筛选报告
            s_report = self.screener.save_report()
            if s_report:
                self.artifacts.append(s_report)

        except Exception as e:
            result["error"] = f"筛选阶段异常: {e}"
            if verbose:
                print(f"\n[PIPELINE STOP] {result['error']}")
            self._finalize(result, verbose)
            return result

        result["success"] = True
        self._finalize(result, verbose)
        return result

    def _finalize(self, result: Dict, verbose: bool) -> None:
        """收尾：填充 artifacts、生成摘要。"""
        result["artifacts"] = self.artifacts
        result["pipeline_summary"] = self._generate_summary(result)
        result["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if verbose and result["success"]:
            self._print_banner("DONE")
            print(result["pipeline_summary"])

    def _generate_summary(self, result: Dict) -> str:
        """生成流水线执行摘要。"""
        lines = [
            f"Pipeline 执行摘要",
            "=" * 50,
            f"因子类型: {self.alpha_type}",
            f"因子名称: {result.get('factor_name', 'N/A')}",
            f"执行时间: {result.get('started_at', '')} ~ {result.get('finished_at', '')}",
            f"最终状态: {'成功' if result['success'] else '失败'}",
            "",
        ]

        if result["error"]:
            lines.append(f"错误: {result['error']}")
            return "\n".join(lines)

        # Stage 1
        b = result.get("build", {})
        lines.append("--- Stage 1: 构建 ---")
        lines.append(f"  生成代码: {b.get('code_length', 0)} 字符")
        lines.append(f"  因子数据: {b.get('parquet_path', 'N/A')}")
        lines.append(f"  说明文档: {b.get('md_path', 'N/A')}")
        lines.append("")

        # Stage 2
        v = result.get("validation", {})
        lines.append("--- Stage 2: 验证 ---")
        for key, ic in (v.get("ic_result") or {}).items():
            icir = ic.get("icir")
            if icir is not None:
                lines.append(f"  {key}: ICIR={icir:.4f}, IC_mean={ic.get('ic_mean', 0):.4f}")
        lines.append("")

        # Stage 3
        s = result.get("screening", {})
        lines.append("--- Stage 3: 筛选 ---")
        lines.append(f"  决策: {s.get('decision', 'N/A').upper()}")
        lines.append(f"  评分: {s.get('score', 0):.2%}")
        lines.append(f"  原因: {s.get('reason', 'N/A')}")
        if s.get("registered"):
            lines.append(f"  已注册到 factor_registry.json")
        lines.append("")

        # Artifacts
        lines.append("--- 产出文件 ---")
        for a in self.artifacts:
            lines.append(f"  {a}")

        return "\n".join(lines)

    def save_report(self, path: str = None) -> str:
        """保存流水线完整报告为 Markdown。"""
        path = path or os.path.join(
            FACTOR_DATA_DIR,
            f"pipeline_{self.alpha_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        )

        content = f"# 因子研究流水线报告\n\n"
        content += f"> 因子类型: {self.alpha_type}\n"
        content += f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        # Stage 1
        content += f"## Stage 1: 因子构建\n\n"
        b = self.build_result
        if b:
            content += f"- 因子名称: {b.get('factor_name', 'N/A')}\n"
            content += f"- 生成代码: {len(b.get('code', ''))} 字符\n"
            content += f"- 因子数据: `{b.get('parquet_path', '')}`\n"
            content += f"- 说明文档: `{b.get('md_path', '')}`\n\n"
            if b.get("markdown"):
                content += f"### 因子说明\n\n{b['markdown']}\n\n"

        # Stage 2
        content += f"## Stage 2: 因子验证\n\n"
        if self.validator:
            content += self.validator.summary()
            content += "\n\n"

        # Stage 3
        content += f"## Stage 3: 因子筛选\n\n"
        if self.screener:
            content += self.screener.summary()
            content += "\n\n"

        # Artifacts
        content += "## 产出文件\n\n"
        for a in self.artifacts:
            content += f"- `{a}`\n"

        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

        self.artifacts.append(path)
        return path

    @staticmethod
    def _print_banner(stage: str) -> None:
        if stage == "START":
            print("")
            print("*" * 62)
            print("***" + " " * 56 + "***")
            print("***" + "   因子研究主流程 (Factor Pipeline)".center(56) + "***")
            print("***" + " " * 56 + "***")
            print("*" * 62)
        elif stage == "DONE":
            print("")
            print("*" * 62)
            print("***" + " " * 56 + "***")
            print("***" + "   全流程执行完毕".center(56) + "***")
            print("***" + " " * 56 + "***")
            print("*" * 62)


# ================================================================
# 2. 便捷函数
# ================================================================

def run_pipeline(alpha_type: str, **kwargs) -> Dict:
    """一键执行因子研究全流程。"""
    pipe = FactorPipeline(alpha_type, **kwargs)
    return pipe.run()


# ================================================================
# 3. 查看历史
# ================================================================

def list_pipeline_history() -> List[Dict]:
    """列出所有历史决策记录（从决策日志读取）。"""
    from factor_screener import load_decisions
    return load_decisions()


def list_registered() -> List[str]:
    """列出所有已注册因子。"""
    import factor_lib as fl
    return fl.list_registered_factors()


# ================================================================
# 自测 / CLI
# ================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="因子研究主流程 — 串联 构建 → 验证 → 筛选",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python factor_pipeline.py 动量
  python factor_pipeline.py 波动率 --min-icir 0.2
  python factor_pipeline.py 反转 --no-register
  python factor_pipeline.py --history
  python factor_pipeline.py --list-registered
        """
    )
    parser.add_argument(
        "alpha_type",
        nargs="?",
        default=None,
        help="因子类型，如 动量、波动率、趋势、成交量、反转",
    )
    parser.add_argument("--model", type=str, default=None, help="LLM 模型名")
    parser.add_argument("--min-icir", type=float, default=None, help="ICIR 绝对值下限")
    parser.add_argument("--no-monotonic", action="store_true", help="不要求分层回测单调性")
    parser.add_argument("--no-register", action="store_true", help="筛选通过后不自动注册")
    parser.add_argument("--periods", type=int, nargs="+", default=[1, 5, 10], help="验证周期")
    parser.add_argument("--groups", type=int, default=5, help="分层回测分组数")
    parser.add_argument("--dry-run", action="store_true", help="仅生成代码不执行")
    parser.add_argument("--history", action="store_true", help="查看历史决策记录")
    parser.add_argument("--list-registered", action="store_true", help="列出已注册因子")
    args = parser.parse_args()

    # --history
    if args.history:
        decisions = list_pipeline_history()
        if not decisions:
            print("暂无历史决策记录。")
        else:
            print(f"历史决策记录 ({len(decisions)} 条):\n")
            for i, d in enumerate(decisions):
                decision = d.get("decision", "?").upper()
                print(f"  [{i+1}] {d.get('factor_name', '?')}: {decision} "
                      f"(评分={d.get('score', 0):.2%}, {d.get('evaluated_at', '?')})")
        sys.exit(0)

    # --list-registered
    if args.list_registered:
        factors = list_registered()
        if not factors:
            print("暂无已注册因子。")
        else:
            import factor_lib as fl
            print(f"已注册因子 ({len(factors)} 个):\n")
            for name in factors:
                info = fl.get_factor_info(name)
                print(f"  {name}")
                print(f"    类型: {info.get('alpha_type', '?')}")
                print(f"    ICIR: {info.get('icir', '?')}")
                print(f"    评分: {info.get('score', 0):.2%}")
                print(f"    注册: {info.get('registered_at', '?')}")
                print()
        sys.exit(0)

    # 主流程
    if args.alpha_type is None:
        parser.print_help()
        print("\n请指定因子类型，例如: python factor_pipeline.py 动量")
        sys.exit(1)

    # 构建规则
    screen_rules = {}
    if args.min_icir is not None:
        screen_rules["min_abs_icir"] = args.min_icir
    if args.no_monotonic:
        screen_rules["require_monotonic"] = False

    if args.dry_run:
        # 只构建，不验证不筛选
        print(f"[DRY RUN] 仅生成代码，不执行验证和筛选\n")
        from factor_builder import FactorBuilder
        builder = FactorBuilder(args.alpha_type, model=args.model)
        result = builder.build()
        if result["success"]:
            print(f"\n因子名称: {result['factor_name']}")
            print(f"代码 ({len(result['code'])} 字符):")
            print(result["code"][:1500])
        else:
            print(f"构建失败: {result.get('error')}")
    else:
        pipe = FactorPipeline(
            args.alpha_type,
            model=args.model,
            screen_rules=screen_rules,
            periods=args.periods,
            n_groups=args.groups,
            register=not args.no_register,
        )
        result = pipe.run()

        # 保存最终报告
        report_path = pipe.save_report()
        print(f"\n完整报告: {report_path}")
