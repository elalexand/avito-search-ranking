import unittest
import numpy as np
import pandas as pd
from experiments.series_text import TitlePairs, HashLogit, causal_stream
from experiments.series_eval import passes, boot

class TemporalTests(unittest.TestCase):
    def render(self, cls, labels, d):
        access=[]
        q=["платье","книга","платье","дом"]*4
        titles=["платье новое","книга","платье","дом"]*4
        def train(day):
            access.append(day)
            yield q,titles,labels[day]
        def score(day):
            yield q,titles
        _,used,f=next(causal_stream(cls(),[d],train,score))
        self.assertEqual(used,[i for i in range(5) if i<=d-2])
        self.assertEqual(access,used)
        return f

    def test_forbidden_labels(self):
        # Меняем все недозревшие, текущие и будущие метки. Включаем тестовые дни.
        for cls in (TitlePairs,HashLogit):
            orig={i:np.array([0,1,0,3]*4,dtype="int8") for i in range(13)}
            for d in (0,1,2,3,4,8,12):
                edited={i:3*(y==0).astype("int8") if i>d-2 or i>4 else y for i,y in orig.items()}
                with self.subTest(model=cls.__name__,day=d):
                    pd.testing.assert_frame_equal(self.render(cls,orig,d),self.render(cls,edited,d),check_exact=True)
            # Положительный контроль: доступные метки реально влияют на результат.
            changed=dict(orig)
            changed[0]=np.array([3,0,1,0]*4,dtype="int8")
            self.assertFalse(self.render(cls,orig,2).equals(self.render(cls,changed,2)))

    def test_day_by_day(self):
        for cls in (TitlePairs,HashLogit):
            def loader(day):
                yield ["а","б"],["в","г"],np.array([0,1])
            def score(day):
                yield ["а","б"],["в","г"]
            self.assertEqual([used for d,used,_ in causal_stream(cls(),[0,1,2,3,4,8,9],loader,score)],
                             [[],[],[0],[0,1],[0,1,2],list(range(5)),list(range(5))])

    def test_pairs(self):
        model=TitlePairs()
        model.update(["а а","а"],["б в","б"],np.array([3,0]))
        model.finish_day()
        f=model.transform(["а","н",""],["б","б",""])
        np.testing.assert_allclose(f.pair_sum_log_n,[np.log(3),0,0])
        np.testing.assert_allclose(f.pair_gain_mean,[3.6/32,.02,.02])
        np.testing.assert_allclose(f.title_past_gain,[.6/31,.6/31,.02])

    def test_gate(self):
        self.assertFalse(passes(0,.003,.0015))
        self.assertFalse(passes(.0013,.0006,.00095))
        self.assertTrue(passes(.001,.001,.001))
        np.testing.assert_allclose(boot([np.zeros(10)]),[0,0])

    def test_inner_and_normalization(self):
        from experiments.series_rank import inner_split, normalize, grid, choose_weights
        self.assertEqual(inner_split([0]),([],0))
        self.assertEqual(inner_split([0,1]),([],1))
        self.assertEqual(inner_split([0,1,2]),([0],2))
        self.assertEqual(inner_split([0,1,2,3]),([0,1],3))
        np.testing.assert_allclose(normalize([1,3,40,40,5],np.array([0,0,1,1,2])),[-1,1,0,0,0])
        self.assertEqual(len(list(grid())),36)
        for w in grid():
            self.assertAlmostEqual(sum(w),1)
            self.assertTrue(all(x>0 and np.isclose(10*x,round(10*x)) for x in w))
        with self.assertRaises(ValueError):
            choose_weights({2:None,3:None,4:None},{},{},grid())

    def test_control_cannot_select(self):
        from experiments.series_submit import selected
        p={"days":[2,3],"rows":[dict(experiment="A",decision="accepted",delta2=.001,
             delta3=.001,delta_cv=.001,day4=-1),dict(experiment="B",decision="rejected",
             delta2=0,delta3=.01,delta_cv=.005,day4=1)],"selected":"A"}
        self.assertEqual(selected(p),"A")
        p["rows"][0]["day4"]=1
        self.assertEqual(selected(p),"A")
        p["selected"]="B"
        with self.assertRaises(ValueError):
            selected(p)

if __name__=="__main__":
    unittest.main()
