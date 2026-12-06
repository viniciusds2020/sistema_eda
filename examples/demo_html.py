"""Generate a self-contained SmartEDA report using only synthetic data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smarteda import Config, SmartEDA


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/smarteda-demo.html"))
    output = parser.parse_args().output

    rng = np.random.default_rng(42)
    n = 240
    reference = pd.DataFrame(
        {
            "valor_pedido": rng.normal(100, 15, n),
            "canal": rng.choice(["web", "loja"], size=n),
        }
    )
    comparison = reference.copy()
    comparison["valor_pedido"] = rng.normal(130, 15, n)
    comparison.loc[comparison.index[:24], "canal"] = None

    eda = SmartEDA(reference, dataset_name="Pedidos sintéticos", config=Config(include_plots=False))
    eda.analyze()
    eda.profile_train_test(comparison)
    eda.run_distribution_tests(comparison)
    eda.generate_html_report(str(output), enable_agent=True, agent_provider="rules")
    print(f"Relatório gerado: {output.resolve()}")


if __name__ == "__main__":
    main()
