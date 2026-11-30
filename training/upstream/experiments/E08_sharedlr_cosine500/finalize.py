from runtime import *
import torch
# No evaluation until the entire prespecified matrix has stopped training.
assert all((root/'runs'/a['name']/'training_complete.json').exists() for a in cfg['arms'])
torch.set_num_threads(4)
for arm in cfg['arms']:
 folder=root/'runs'/arm['name']
 if (folder/'test_metrics.json').exists():continue
 checkpoint=folder/'best_checkpoint';meta=json.loads((checkpoint/'joint_config.json').read_text())
 val=readl(folder/'best_validation_predictions.jsonl');threshold,caps=calibrate([r['hack_label'] for r in val],[r['p'] for r in val])
 writej(folder/'threshold_selection.json',{'threshold':threshold,'caps':caps,'basis':'validation only','iteration':meta['iteration']})
 encoder=make_encoder(str(checkpoint),arm['encoding'],False);head=make_head(arm['normalizer']).cuda()
 head.load_state_dict(torch.load(checkpoint/'localization_head.pt',weights_only=True,map_location='cpu'))
 test=split('test');assert len(test)==1037
 pred,_,cov=predict(encoder,head,test,folder/'test_predictions.jsonl')
 result=evaluate([r['hack_label'] for r in pred],[r['p'] for r in pred],threshold,caps)
 result.update(arm=arm,checkpoint_iteration=meta['iteration'],coverage=cov,selection='minimum validation BCE; test never used for selection')
 writej(folder/'test_metrics.json',result)
 del encoder,head;torch.cuda.empty_cache()
writej(root/'evaluation_complete.json',{'arms':len(cfg['arms']),'test_population':1037,'no_test_feedback':True})
