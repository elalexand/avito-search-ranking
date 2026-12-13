"""Воспроизведение серии в отдельном каталоге или с доверенным кэшем E5."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def run(*args):
    print(">",*args,flush=True)
    subprocess.run([sys.executable,"-u",*map(str,args)],check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--resume",action="store_true",help="Применять только к тому же запуску, коду и данным")
    args=p.parse_args()
    data=args.data.resolve()
    os.chdir(Path(__file__).resolve().parents[1])
    for var,num in [("OMP_NUM_THREADS","4"),("OPENBLAS_NUM_THREADS","1"),("VECLIB_MAXIMUM_THREADS","1")]:
        os.environ[var]=num
    work=Path(".cache/series")
    lock=Path("reports/series_selection.json")
    if not args.resume and (lock.exists() or work.exists() and any(work.iterdir())):
        raise SystemExit("Для нового эксперимента распакуйте код в чистую папку. Для продолжения укажите --resume.")
    if not all((data/file).is_file() for file in ("train.csv.gz","test.csv.gz","sample_submission.csv",
                                                    "packed_sample_submission.csv")):
        raise SystemExit("Проверьте путь к исходным данным")
    run("-m","unittest","-v","tests.test_series")
    if not Path(".cache/train-0.pkl").exists():
        run("-m","ranking.prepare","--data",data,"--reports","reports/series_prepare")
    if not all(Path(f".cache/improve/train-{d}.pkl").exists() for d in range(5)):
        run("-c","from experiments.series_base import CACHE, BASE; from pathlib import Path; import sys; from ranking.query_features import prepare_extras; "
            "prepare_extras(Path(sys.argv[1]),CACHE,BASE)",data)
    run("-m","experiments.series_base")
    if not lock.exists():
        if not all((work/f"{name}-{d}.pkl").exists() for name in ("E8_all","E8_past") for d in range(5)):
            run("-m","ranking.data","--data",data)
        run("-m","experiments.series_eval","E8_all","E8_past")
        for name in ("E9","E10"):
            if not all((work/f"{name}-{d}.pkl").exists() for d in range(5)):
                run("-m","experiments.series_text",name)
            run("-m","experiments.series_eval",name)
        run("-m","experiments.series_selection","freeze")
    run("-m","experiments.series_selection","control")
    run("-m","experiments.series_submit","--data",data)
    run("-m","experiments.check_series")

if __name__=="__main__":
    main()
