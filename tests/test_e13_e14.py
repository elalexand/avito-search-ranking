"""Тесты времени, сегментов, соседей и запрета на выпуск TXT без прохождения CV."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from experiments import make_e13_e14 as run
from experiments import round_features as rf
from experiments.round_fit import blend
from experiments.round_neighbors import neighbors,transform,similarities

def toy():
    return pd.DataFrame(dict(category=[1,1,2,1],item_age_days=[.2,.2,30,2],
        log_price_pct=[.1,.1,.9,.4],location_id=[1,1,2,3],pctr=[.1,.7,.5,.6],
        norm=["дом дом","дом","кот","дом кот"],target=[3,0,1,0]))

class ResidualTests(unittest.TestCase):
    def test_smoothing_and_segments(self):
        f=toy()
        state=rf.Residual()
        cold=state.transform(f)
        np.testing.assert_allclose(cold.iloc[:,::2],1.)
        np.testing.assert_allclose(cold.adjusted_place,f.pctr)
        state.update(f)
        x=state.transform(f)
        self.assertEqual(x.shape,(4,8))
        for col in ("k_cat_age","k_cat_price","k_place","k_word"):
            self.assertAlmostEqual(x.loc[1,col],6/5.1,places=6)
        self.assertAlmostEqual(x.loc[3,"k_word"],(6/5.1+6/5.5)/2,places=6)
        self.assertEqual(x.loc[3,"k_cat_age"],1.)
        np.testing.assert_allclose(x.adjusted_place,x.k_place*f.pctr,rtol=1e-6)

    def test_change_labels(self):
        # Проверяется фактический путь build_e13 со счётчиком прочитанных дней.
        def calculate(d,mutations):
            seen=[]
            def loader(t,history=False):
                f=toy()
                if t in mutations:
                    f["target"]=0
                if history:
                    seen.append(t)
                    return f
                return f.drop(columns="target")
            with patch.object(rf,"inputs",loader),patch.object(rf,"save_block") as write,patch("builtins.print"):
                rf.build_e13([d])
            self.assertEqual(seen,[t for t in range(5) if t<=d-2])
            return write.call_args.args[3]
        for d in [0,1,2,3,4,8,9,10,11,12]:
            base=calculate(d,set())
            forbid={t for t in range(13) if t>d-2 or t>4}
            pd.testing.assert_frame_equal(base,calculate(d,forbid),check_exact=True)
            if d>=2:
                self.assertFalse(base.equals(calculate(d,{0})))

class NeighborTests(unittest.TestCase):
    def test_cosine_against_sklearn(self):
        t=["книга 1","книга 2","книга книга 3","дом","", "о"]
        w=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False).fit_transform(t).toarray()
        c=TfidfVectorizer(analyzer="char",ngram_range=(3,5),lowercase=False).fit_transform(t).toarray()
        z=normalize(np.hstack([w,c]))
        np.testing.assert_allclose(similarities(t),z@z.T,atol=1.e-12)

    def test_top5_self_and_typicality(self):
        t=["лист"]*6+["книга"]
        prices=np.array([100,2,4,6,8,10,500])
        pctr=np.array([.9,.1,.2,.3,.4,.5,1.])
        age=np.array([5,1,3,5,7,9,100])
        a=neighbors(t,prices,pctr,age)
        np.testing.assert_allclose(a[0],[100/6,.4,3.5,5/6])
        self.assertAlmostEqual(a[6,3],0.)

    def test_short_and_zero_prices(self):
        a=neighbors(["a","x"],np.array([10,0]),np.array([.1,.2]),np.array([1,0]))
        self.assertTrue(np.isnan(a[0,0]))
        np.testing.assert_allclose(a[1],[0,.1,1,0])
        self.assertTrue(np.isnan(neighbors([""],None,None,None)).all())

    def test_no_other_search(self):
        f=pd.DataFrame(dict(search_id=["a","b","a","c"],item_id=["3","1","2","4"],
            norm=["книга","дом","книга","дом"],price=[1,3,2,5],pctr=[.4,.1,.9,.2],
            item_age_days=[3,2,1,5]))
        expected=transform(f)
        f.loc[1,["norm","price","pctr"]]=["книга",9000,.99]
        pd.testing.assert_frame_equal(expected,transform(f),check_exact=True)
        np.testing.assert_allclose(expected.iloc[0],[.5,-.5,2,1])

class GateTests(unittest.TestCase):
    def test_blend(self):
        a=pd.DataFrame(dict(search_id=["a","a","b"],item_id=["2","3","5"],score=[3.,4.,1.]))
        b=a.assign(score=[.8,.2,7.])
        np.testing.assert_allclose(blend(a,b).score,[.8,-.8,0.])

    def test_strict_cv(self):
        self.assertFalse(run.ok(.001,.001,.001))
        self.assertFalse(run.ok(0,.004,.002))
        self.assertTrue(run.ok(.0002,.0022,.0012))
        rows=[dict(experiment="E13",delta2=.0002,delta3=.0022,delta_cv=.0012,cv=.303,day4=0),
              dict(experiment="E14",delta2=-.0002,delta3=.004,delta_cv=.0019,cv=.304,day4=1)]
        self.assertEqual(run.winner(rows),"E13")
        rows[1]["day4"]=0
        self.assertEqual(run.winner(rows),"E13")

    def test_no_submission(self):
        with TemporaryDirectory() as tmp:
            lock=Path(tmp)/"selection.json"
            lock.write_text(json.dumps(dict(rows=[dict(experiment="E14",delta2=.001,delta3=.001,
                delta_cv=.001,cv=.3)],days=[2,3],threshold_strict=.001,selected=None)))
            with patch.object(run,"LOCK",lock),patch.object(run,"predict_round") as fit, \
                 patch.object(run.subprocess,"run") as pack,patch("builtins.print"):
                run.submit(Path(tmp))
                fit.assert_not_called()
                pack.assert_not_called()

if __name__=="__main__":
    unittest.main()
