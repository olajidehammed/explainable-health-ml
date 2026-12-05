import unittest
import numpy as np
import pandas as pd
from ml import generate, split, candidates, train, calibrated, metrics, shapley, permutation, log_odds, FEATURES

class MLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.y=generate(600,123);cls.fit,cls.cal,cls.test=split(cls.y,123)
        cls.models,cls.cv,cls.selected,cls.calibrator=train(cls.x,cls.y,cls.fit,cls.cal,123)
    def test_generate_reproducible(self):
        x,y=generate(600,123);pd.testing.assert_frame_equal(x,self.x);np.testing.assert_array_equal(y,self.y)
    def test_schema(self):
        self.assertEqual(list(self.x),FEATURES);self.assertTrue(np.isin(self.y,[0,1]).all());self.assertGreater(self.x.isna().sum().sum(),0)
    def test_small_sample_rejected(self):
        with self.assertRaises(ValueError):generate(99)
    def test_split_disjoint(self):
        sets=[set(a) for a in (self.fit,self.cal,self.test)];self.assertEqual(len(set.union(*sets)),600);self.assertEqual(sum(map(len,sets)),600);self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    def test_split_sizes(self):self.assertEqual(tuple(map(len,(self.fit,self.cal,self.test))),(360,120,120))
    def test_split_stratified(self):
        for s in (self.fit,self.cal,self.test):self.assertLess(abs(self.y[s].mean()-self.y.mean()),.015)
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):train(self.x,self.y,self.fit,self.fit)
    def test_preprocessing_within_pipeline(self):
        for pipe,grid in candidates().values():self.assertEqual(pipe.steps[0][0],'impute')
    def test_training_only_imputation(self):
        for model in self.models.values():np.testing.assert_allclose(model.named_steps['impute'].statistics_,np.nanmedian(self.x.iloc[self.fit],axis=0))
    def test_selection(self):self.assertEqual(self.selected,max(self.cv,key=lambda k:self.cv[k]['cv_auc']))
    def test_calibrated_probabilities(self):
        p=calibrated(self.models[self.selected],self.calibrator,self.x.iloc[self.test]);self.assertEqual(len(p),120);self.assertTrue(((p>=0)&(p<=1)).all())
    def test_log_odds_boundaries(self):self.assertTrue(np.isfinite(log_odds(np.array([0,.5,1]))).all())
    def test_metrics_hand(self):
        m=metrics([0,0,1,1],[.1,.4,.2,.8]);self.assertAlmostEqual(m['auc'],.75);self.assertAlmostEqual(m['brier'],.2125);self.assertEqual((m['tn'],m['fp'],m['fn'],m['tp']),(1,1,1,1));self.assertEqual(m['sensitivity'],.5)
    def test_single_class_metrics(self):
        m=metrics([0,0],[.1,.2]);self.assertIsNone(m['auc']);self.assertIsNone(m['sensitivity']);self.assertEqual(m['specificity'],1)
    def test_invalid_metrics(self):
        for y,p in [([0],[np.nan]),([1],[2]),([2],[.2]),([],[])]:
            with self.assertRaises(ValueError):metrics(y,p)
    def test_shapley_additive(self):
        bg=pd.DataFrame([[0,0],[1,1]],columns=['a','b']);base,phi,p=shapley(lambda x:.1+.2*x.a+.3*x.b,[1,0],bg);np.testing.assert_allclose(phi,[.1,-.15]);self.assertAlmostEqual(base+sum(phi),p)
    def test_shapley_interaction(self):
        bg=pd.DataFrame([[0,0]],columns=['a','b']);base,phi,p=shapley(lambda x:x.a*x.b,[1,1],bg);np.testing.assert_allclose(phi,[.5,.5]);self.assertAlmostEqual(base+sum(phi),p)
    def test_shapley_dummy(self):
        bg=pd.DataFrame([[0,0],[1,1]],columns=['a','b']);_,phi,_=shapley(lambda x:x.a,[1,0],bg);self.assertAlmostEqual(phi[1],0)
    def test_shapley_real_pipeline(self):
        predict=lambda x:calibrated(self.models[self.selected],self.calibrator,x);bg=self.x.iloc[self.fit[:8]];row=self.x.iloc[self.test[0]];base,phi,p=shapley(predict,row,bg);self.assertAlmostEqual(base+sum(phi),p,places=10);self.assertAlmostEqual(p,predict(row.to_frame().T)[0],places=10)
    def test_permutation_ignores_dummy(self):
        x=pd.DataFrame({'a':[0,0,1,1]*10,'b':[0,1,0,1]*10});y=x.a.to_numpy();r=permutation(lambda t:t.a.to_numpy(),x,y,123);self.assertEqual(r[0]['feature'],'a');self.assertGreater(r[0]['mean_drop'],.2);self.assertEqual(r[1]['mean_drop'],0)
