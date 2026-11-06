import pathlib,json,csv,bisect,collections,re,argparse
parser=argparse.ArgumentParser();parser.add_argument("--artifact",type=pathlib.Path,required=True);parser.add_argument("--output",type=pathlib.Path,required=True);args=parser.parse_args()
r=args.artifact;a=json.load(open(r/'analysis.json'));ranges=[]
with open(r/'sdk/cohort-prefill128k4_marker_api_trace.csv')as f:
 for z in csv.DictReader(f):
  m=re.match(r'ds4\.cohort\.(prepare_member|packed_compute) ',z['Function'])
  if m:ranges.append((int(z['Start_Timestamp']),int(z['End_Timestamp']),m[1]))
ranges.sort();starts=[z[0]for z in ranges];sums=collections.defaultdict(lambda:collections.Counter());shapes=collections.defaultdict(lambda:collections.Counter());weights=collections.defaultdict(lambda:collections.Counter())
roles={1280:'Q_A',32768:'Q_B',1024:'output_A_group',5120:'output_B',25600:'Engram_KV'}
with open(r/'sdk/cohort-prefill128k4_kernel_trace.csv')as f:
 for z in csv.DictReader(f):
  s,e=int(z['Start_Timestamp']),int(z['End_Timestamp']);name=z['Kernel_Name']
  if not a['begin_ns']<=s<a['end_ns']:continue
  i=bisect.bisect_right(starts,s)-1;phase=ranges[i][2]if i>=0 and e<=ranges[i][1] else 'outside';t=(e-s)/1e9
  if name.startswith('Cijk_'):
   sums[phase]['all_dense_s']+=t;sums[phase]['all_dense_count']+=1
   if '_BBS_'in name:
    x=int(z['Grid_Size_X']);role=roles.get(x,'other_BF16') if phase=='prepare_member' else 'BF16_other_phase'
    sums[phase][role+'_s']+=t;sums[phase][role+'_count']+=1;shapes[role][tuple(z[k]for k in ['Grid_Size_X','Grid_Size_Y','Grid_Size_Z','Workgroup_Size_X'])]+=1
  if 'dequantize_mxfp8' in name:weights[phase]['seconds']+=t;weights[phase]['count']+=1
result={'scope':'current fullprofile temporal marker-contained kernel rows; source-checked BF16 global-grid dominant role census, not arguments/complete eligible graph cost','phase_sums':{k:dict(v)for k,v in sums.items()},'weight_decodes':{k:dict(v)for k,v in weights.items()},'roles_grid_counts':{k:[{'grid':x,'count':n}for x,n in v.items()]for k,v in shapes.items()}}
p=args.output;p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['phase_sums'],indent=2));print(result['weight_decodes'])
