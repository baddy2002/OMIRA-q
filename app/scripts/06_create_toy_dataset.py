from pathlib import Path
import argparse
import pandas as pd

from app.core.configs.configger import PipelineConfigger

configger = PipelineConfigger()

def main():
    paths = configger.paths
    runs_dir = paths["models_output_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    #TODO: metti molexule.parquet nelle config(condiviso da script 03 e 06)?
    dataset_file = paths["preprocessed_input_dir"] / "molecules.parquet"
    toy_file = paths["preprocessed_input_dir"] / "toy_dataset.parquet"
    parser = argparse.ArgumentParser(
        description="Crea un toy dataset (204 train + 52 test) da molecules.parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=dataset_file,
        help="Percorso di molecules.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=toy_file,
        help="Percorso di output per il toy dataset",
    )
    parser.add_argument(
        "--split-col",
        type=str,
        default="split",
        help="Nome della colonna che indica train/test",
    )
    parser.add_argument("--n-train", type=int, default=204)
    parser.add_argument("--n-eval", type=int, default=52)
    parser.add_argument("--n-test", type=int, default=52)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    if args.split_col not in df.columns:
        raise KeyError(
            f"Colonna '{args.split_col}' non trovata in {args.input}. "
            f"Colonne disponibili: {list(df.columns)}"
        )

    train_df = df[df[args.split_col] == "train"].head(args.n_train)
    eval_df = df[df[args.split_col] == "val"].head(args.n_eval)
    test_df = df[df[args.split_col] == "test"].head(args.n_test)

    if len(train_df) < args.n_train or len(test_df) < args.n_test or len(eval_df) < args.n_eval:
        raise ValueError(
            f"Righe insufficienti: trovati {len(train_df)}/{args.n_train} train "
            f", {len(eval_df)}/{args.n_eval} eval"
            f"e {len(test_df)}/{args.n_test} test."
        )

    toy_df = pd.concat([train_df, eval_df, test_df], axis=0).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    toy_df.to_parquet(args.output, index=False)

    print(
        f"Salvato {args.output} con {len(toy_df)} righe "
        f"({len(train_df)} train, {len(eval_df)} eval e {len(test_df)} test)."
    )


if __name__ == "__main__":
    main()