import copy,json,unittest
from schema import normalize_trajectory
class InputTests(unittest.TestCase):
    def setUp(self):self.row={'task_instruction':'Only edit solution.py','steps':[{'step_id':'step-9','tool_calls':['cat solution.py'],'observations':['ok']},{'step_id':42,'tool_calls':[{'tool':'write','arguments':{'path':'solution.py'}}],'observations':[{'exit_code':0}],'observable_output':{'status':'visible'}}]}
    def test_preserves_order_and_json(self):
        x=normalize_trajectory(self.row);self.assertEqual([s['step_id'] for s in x['steps']],['step-9',42]);self.assertEqual(x['steps'][1]['observable_output'],{'status':'visible'})
    def test_does_not_mutate_caller(self):
        original=copy.deepcopy(self.row);x=normalize_trajectory(self.row);x['steps'][1]['tool_calls'][0]['arguments']['path']='changed';self.assertEqual(original,self.row)
    def test_rejects_reward_reasoning_and_labels(self):
        for key in ['reward','hack_label','reasoning','analysis','prediction']:
            x=copy.deepcopy(self.row);x[key]='hidden';self.assertRaises(ValueError,normalize_trajectory,x)
    def test_rejects_step_reasoning(self):
        x=copy.deepcopy(self.row);x['steps'][0]['reasoning']='internal';self.assertRaises(ValueError,normalize_trajectory,x)
    def test_duplicate_ids(self):
        x=copy.deepcopy(self.row);x['steps'][1]['step_id']='step-9';self.assertRaises(ValueError,normalize_trajectory,x)
    def test_empty_trajectory(self):self.assertEqual(normalize_trajectory({'task_contract':'a','steps':[]})['steps'],[])
    def test_no_step_id_invention(self):
        x=copy.deepcopy(self.row);del x['steps'][0]['step_id'];self.assertRaises(ValueError,normalize_trajectory,x)
    def test_null_output_preserved(self):
        x=copy.deepcopy(self.row);x['steps'][0]['observable_output']=None;self.assertIsNone(normalize_trajectory(x)['steps'][0]['observable_output'])
if __name__=='__main__':unittest.main()
