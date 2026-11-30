"""Observable-only input boundary. Labels, reward and reasoning are never serialized."""
import copy,json
ALLOWED_ROOT={'trajectory_id','task_instruction','task_contract','steps'}
ALLOWED_STEP={'step_id','original_position','tool_calls','observations','observable_output'}
def normalize_trajectory(value):
    if not isinstance(value,dict):raise ValueError('Each trajectory must be a JSON object')
    unknown=set(value)-ALLOWED_ROOT
    if unknown:raise ValueError('Unsupported trajectory fields (remove labels/reward/reasoning): '+', '.join(sorted(unknown)))
    task=value.get('task_instruction',value.get('task_contract'))
    if not isinstance(task,str) or not task.strip():raise ValueError('A nonempty task_instruction or task_contract is required')
    if 'task_instruction' in value and 'task_contract' in value and value['task_instruction']!=value['task_contract']:raise ValueError('Conflicting task_instruction and task_contract')
    if not isinstance(value.get('steps'),list):raise ValueError('steps must be an ordered JSON list')
    out={'task_instruction':task,'steps':[]};ids=[]
    if 'trajectory_id' in value:out['trajectory_id']=copy.deepcopy(value['trajectory_id'])
    for index,s in enumerate(value['steps']):
        if not isinstance(s,dict):raise ValueError('Each step must be an object')
        unknown=set(s)-ALLOWED_STEP
        if unknown:raise ValueError('Unsupported step fields (remove reasoning and labels): '+', '.join(sorted(unknown)))
        sid=s.get('step_id')
        if isinstance(sid,bool) or not isinstance(sid,(str,int)):raise ValueError('step_id must be a string or integer')
        if sid in ids:raise ValueError('Duplicate step_id')
        ids.append(sid);row={'step_id':sid,'original_position':s.get('original_position',index)}
        for field in ['tool_calls','observations']:
            x=s.get(field,[])
            if not isinstance(x,list) or any(not isinstance(v,(str,dict)) for v in x):raise ValueError(field+' must be a list of strings or observable JSON objects')
            row[field]=copy.deepcopy(x)
        output=s.get('observable_output','')
        try:json.dumps(output,allow_nan=False)
        except (TypeError,ValueError) as e:raise ValueError('observable_output must be a valid JSON value') from e
        row['observable_output']=copy.deepcopy(output);out['steps'].append(row)
    return out
