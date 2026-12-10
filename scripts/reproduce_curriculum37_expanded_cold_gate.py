"""Reproduce the private 37.2 Firestone Major Timewarp evidence audit."""
import argparse
import collections,hashlib,json,re
from pathlib import Path
from lxml import etree

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'results/patch-37.2'
OVER=ROOT/'results/diagnosis-37.2/opponents/firestone-258741/source-overlap.json'
FROZEN=ROOT/'results/curriculum-37.2/stage2/expanded-cold-gate.json'
TARGET='BG34_Treasure_902'; E=TARGET+'e'; ORD='BG34_Treasure_966'; INVEST='BG34_Treasure_300'
SOURCE='BG34_BlackMarket'; SKIP=SOURCE+'_Skip'; IDS={TARGET,E,ORD,INVEST,SOURCE,SKIP}
TRACK={'25','26','295','20','40','47','48','49','50','313','4443','4444','4451','4514','4637','2042'}
DBF='126156'
EL={'FullEntity','ShowEntity','ChangeEntity','GameEntity','Player'}
def read(p): return json.loads(p.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def file_hash(p):
  with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def turn(n):return (n+1)//2
def fs(seed):return 'fs-'+sha(f'heartstone/firestone/258741/{int(seed)}'.encode())[:24]

class Scan:
 def __init__(self):
  self.stack=[]; self.games=[]; self.game=None; self.entity={}; self.tags=collections.defaultdict(dict); self.game_eid=None
 def data(self,data): pass
 def start(self,name,a):
  parent=self.stack[-1] if self.stack else ('',None)
  obj=None
  if name=='Game':
   self.game=dict(build=int(a['buildNumber']),mode=int(a['gameType']),scenario=int(a['scenarioID']),fmt=int(a['formatType']),
                  source=fs(a['gameSeed']),start_clock=a.get('ts'),seed=int(a['gameSeed']),raw=0,maxraw=0,menus=[],effects=[],
                  main=None,private=None,economy=[],moved=[],invest=collections.Counter(),match=collections.Counter(),season=False,meta=int(a['type']))
   self.games.append(self.game)
   self.entity={}; self.tags=collections.defaultdict(dict)
   self.game_eid=None
  g=self.game
  if g is None:
   self.stack.append((name,obj))
   return
  if any(v in (TARGET, E, ORD, DBF) for v in a.values()):
   for k,v in a.items():
    if v in (TARGET,E,ORD,DBF): g['match'][v,name,k]+=1
  if name in EL:
   identity=a.get('id') or a.get('entity')
   card=a.get('cardID')
   if card and identity: self.entity[identity]=card
   obj=dict(id=identity,card=card,clock=a.get('ts'),parent_actor=parent[1] if parent[0]=='Block' else None)
   if name=='GameEntity': self.game_eid=identity
   if name=='Player' and a.get('isMainPlayer')=='true':
    g['main']=(identity,a.get('playerID'))
    if a.get('accountHi') not in (None,'0') and a.get('accountLo') not in (None,'0'):
     g['private']=sha(('local-investigation-only/'+a['accountHi']+'/'+a['accountLo']).encode())
  elif name=='Tag' and parent[0] in EL:
   p=parent[1]
   k=a.get('tag');v=a.get('value')
   if p['id'] and k in TRACK:
    self.tags[p['id']][k]=v
    if p['id']==self.game_eid and k=='20':
     g['raw']=int(v);g['maxraw']=max(g['maxraw'],g['raw'])
    if p['id']==self.game_eid and k=='2042' and int(v)%(2**32)!=g['seed']%(2**32):
     raise ValueError('GameEntity seed does not match declared source')
    if k=='4637':g['season']=True
  elif name=='TagChange':
   k=a.get('tag');v=a.get('value');i=a.get('entity')
   if i and k in TRACK:
    before=self.tags[i].get(k)
    self.tags[i][k]=v
    if g['main'] and i==g['main'][0] and k in ('25','26','295'):
     g['economy'].append(dict(raw=g['raw'],ts=a.get('ts'),tag=k,before=None if before is None else int(before),after=int(v)))
    if k=='49' and v=='3':
     g['moved'].append(dict(raw=g['raw'],ts=a.get('ts'),entity=i))
    if i==self.game_eid and k=='20':
     g['raw']=int(v);g['maxraw']=max(g['maxraw'],g['raw'])
    if k=='4637':g['season']=True
  elif name=='Choices':
   obj=dict(source=a.get('source'),raw=g['raw'],time=a.get('ts'),owner=a.get('playerID'),type=a.get('type'), choices=[])
  elif name=='Choice' and parent[0]=='Choices': parent[1]['choices'].append((int(a.get('index','0')),a['entity']))
  elif name=='Block':
   actor=a.get('entity');obj=dict(id=actor,card=self.entity.get(actor),type=a.get('type'))
   if obj['card']==INVEST and obj['type']=='7' and turn(g['raw'])==6:
    g['invest'][self.tags[actor].get('50')]+=1
  self.stack.append((name,obj))
 def end(self,name):
  current,obj=self.stack.pop()
  assert name==current
  if self.game is None:return
  g=self.game
  if name=='Choices':
   card=self.entity.get(obj['source'])
   opts=[(self.entity.get(i),i) for _,i in sorted(obj['choices'])]
   if card in (SOURCE,ORD,TARGET) or any(k in (TARGET,ORD,E,SKIP) for k,_ in opts):
    owner=obj['owner']
    player_entities=[owner]
    if g['main'] and owner in g['main']:player_entities=list(g['main'])
    gold={self.tags[p].get('4443') for p in player_entities} - {None}
    opened={self.tags[p].get('4451') for p in player_entities} - {None}
    player_tags=self.tags[g['main'][0]] if g['main'] else {}
    g['menus'].append(dict(menu_economy={k:int(player_tags[k]) if k in player_tags else None for k in ('25','26','295','4443','4444')},
                           option_entities={i:k for k,i in opts},
                           source_card=card,raw_turn=obj['raw'],at=obj['time'],type=obj['type'],owner_pic=owner,
                           recorder=bool(g['main'] and owner in g['main']),opts=[k for k,_ in opts],
                           distinct_entities=len({i for _,i in opts}),chronum=sorted(int(v) for v in gold),
                           in_progress=sorted(int(v) for v in opened),
                           investment_bought=bool(g['invest'].get(owner)) if owner else False))
  if name in ('ShowEntity','FullEntity','ChangeEntity') and obj['card'] in (E,TARGET,ORD):
   i=obj['id']; attrs=self.tags[i]; actor=obj['parent_actor']
   g['effects'].append(dict(card=obj['card'],event=name,raw_turn=g['raw'],ts=obj['clock'],
       controller_is_recorder=bool(g['main'] and attrs.get('50') in g['main']),zone=attrs.get('49'),
       attached_card=self.entity.get(attrs.get('40')),creator_card=self.entity.get(attrs.get('313')),
       block_type=actor['type'] if actor else None,block_actor_card=actor['card'] if actor else None))
  if name=='Game': self.game=None
 def close(self):return self.games


def verify_targeted_purchase(files, source_groups, currency):
    """Reconcile the one ChosenEntities sequence the general scan did not join."""
    source = "fs-18c22a1c0a06fd5ee8a2e0f1"
    item = "BG34_Giant_327"
    open_time = "22:12:20.401879"
    choice_time = "22:12:50.745833"
    purchase_time = "22:12:51.062043"
    expected = source_groups[source]["xml_sha256"][0]
    path = next(path for path in files if file_hash(path) == expected)
    owner = None
    game_entity = None
    raw_turn = 0
    cards = {}
    observed_currency = {}
    choice_entities = {}
    market_source = None
    initial = {}
    updates = []
    received = None
    for event, node in etree.iterparse(str(path), events=("start", "end"), resolve_entities=False,
                                        no_network=True, load_dtd=False, huge_tree=False):
        if event == "end":
            if node.getparent() is not None:
                node.clear()
                while node.getprevious() is not None:
                    del node.getparent()[0]
            continue
        tag = node.tag
        timestamp = node.get("ts", "")
        eid = node.get("entity")
        if tag == "GameEntity":
            game_entity = node.get("id")
        if tag == "Player" and node.get("isMainPlayer") == "true":
            owner = node.get("id")
        if tag in ("FullEntity", "ShowEntity", "ChangeEntity") and node.get("cardID"):
            cards[node.get("id") or eid] = node.get("cardID")
        if tag == "Choices" and timestamp == open_time:
            market_source = (raw_turn, cards.get(node.get("source")))
            initial = dict(observed_currency)
            choice_entities[open_time] = set()
        if tag == "ChosenEntities" and timestamp == choice_time:
            choice_entities[choice_time] = set()
        if tag == "Choice":
            parent_time = node.getparent().get("ts")
            if parent_time in choice_entities and cards.get(eid) == item:
                choice_entities[parent_time].add(eid)
        if tag == "TagChange":
            key = node.get("tag")
            val = node.get("value")
            if eid == game_entity and key == "20":
                raw_turn = int(val)
            if eid == owner and key in ("25", "26", "295", "4443"):
                before = observed_currency.get(key)
                observed_currency[key] = int(val)
                if timestamp == purchase_time:
                    updates.append((key, before, int(val), raw_turn))
            if timestamp == purchase_time and key == "49" and val == "3" and cards.get(eid) == item:
                received = eid
        if timestamp > purchase_time and updates:
            break

    if (market_source != (17, SOURCE) or initial["26"] - initial["25"] != 2 or initial["4443"] != 4
            or not all(received in choice_entities[t] for t in (open_time, choice_time))
            or ("25", 0, 2, 17) not in updates or ("26", 0, 11, 17) not in updates):
        raise ValueError("Prior focused Major purchase witness no longer matches")
    row = currency["anonymous_control_examples"][source]
    if row["transaction_supported_opening_balance"] is None:
        if row["observed_resources_minus_used"] != 2 or row["restored_regular_recruit_resources"] is not None:
            raise ValueError("General and targeted currency audit disagree")
        row.update(
            transaction_supported_opening_balance=2,
            matched_purchases=[dict(at=purchase_time, offered_card=item, debit=2, resources_used_after=2)],
            restored_regular_recruit_resources=11,
            restored_regular_recruit_time=purchase_time,
            explicit_choice_confirmation_time=choice_time,
            verification="Focused trace joined the initial Major menu entity to ChosenEntities, then its HAND arrival, "
                         "same-clock raw TURN 17 debit and ordinary resource restoration.",
        )
        currency["transaction_supported_opening_balance_distribution"][2] += 1
        currency["missing_transaction_supported_opening_balance"] -= 1
        currency["recorder_restored_regular_recruit_resources_distribution"][11] += 1
    if (sum(currency["transaction_supported_opening_balance_distribution"].values())
            + currency["missing_transaction_supported_opening_balance"] != 64):
        raise ValueError("Missing or duplicate currency adjudication")


def run(xml, output):
    files=sorted(xml.glob('*.xml')); known=read(OVER)
    seengroups={r['source_game']:r for r in known['groups']}
    docs=[]; digestlist=[]
    for i,p in enumerate(files):
     decoder=Scan()
     parser=etree.XMLParser(target=decoder,resolve_entities=False,load_dtd=False,no_network=True,
           dtd_validation=False,attribute_defaults=False,huge_tree=False,recover=False)
     h=hashlib.sha256()
     with p.open('rb') as stream:
      for b in iter(lambda:stream.read(262144),b''):
       h.update(b);parser.feed(b)
     games=parser.close()
     digest=h.hexdigest()
     groups={g['source'] for g in games}
     assert len(groups)==1 and digest in seengroups[next(iter(groups))]['xml_sha256']
     docs.extend(games);digestlist.append(digest)
     if i%17==16: print('parsed xml',i+1,flush=True)
    unique={g['source'] for g in docs}
    old_gate=read(P/'dec02-training-gate.json')
    prior_observed=read(P/'observed-offers.json')
    old_major={tuple(x['cards']) for x in prior_observed['offers'] if x['turn']==9}
    solo=[g for g in docs if (g['build'],g['mode'],g['scenario'])==(258741,23,3459)]
    assert len(unique)==len(files)==len(set(digestlist))==68 and len({g['source'] for g in solo})==67

    def is_menu(m):
     opts=m['opts']
     return (m['source_card']==SOURCE and m['type']=='2' and m['raw_turn'] in (11,17)
            and m['distinct_entities']==len(opts) and all(opts) and opts.count(SKIP)<=1
            and sum(card!=SKIP for card in opts)==5)
    by_turn={6:{},9:{}}
    raw_tavern_counts=collections.Counter()
    market_shapes=collections.Counter()
    ordinary_sources={}
    economics={}
    ench_sources={}; master_sources={}; numeric_sources={}
    recorders=collections.Counter(g['private'] for g in solo if g['private'])
    for g in solo:
     for m in g['menus']:
      if m['source_card']==SOURCE:
       raw_tavern_counts[(m['raw_turn'],m['recorder'],is_menu(m))]+=1
       market_shapes[m['raw_turn'],m['type'],len(m['opts']),m['opts'].count(None),m['opts'].count(SKIP)]+=1
      if is_menu(m):
       t=turn(m['raw_turn']); opts=tuple(x for x in m['opts'] if x!=SKIP)
       identity=(g['source'],m['owner_pic'],opts)
       by_turn[t].setdefault(identity,m)
       if t==9:
        economics[g['source']]=(g,m)
      if m['source_card']==ORD or (m['source_card']==SOURCE and ORD in m['opts']):
       row=dict((k,v) for k,v in m.items() if k in ('raw_turn','at','source_card','opts','recorder','in_progress'))
       ordinary_sources.setdefault(g['source'],[]).append(row)
     if g['match'] and any(k[0]==E for k in g['match']):
      ench_sources[g['source']]=[w for w in g['effects'] if w['card']==E]
     if any(k[0]==TARGET for k in g['match']):
      master_sources[g['source']]=[dict(card=k[0],event=k[1],attr=k[2],count=v) for k,v in g['match'].items() if k[0]==TARGET]
     if any(k[0]==DBF for k in g['match']):
      numeric_sources[g['source']]=[dict(event=k[1],attr=k[2],count=v) for k,v in g['match'].items() if k[0]==DBF]
    def menu_summary(t):
     data=by_turn[t]
     return dict(complete_menu_records=len(data),lobbies=len({g for g,_,_ in data}),
          recorder_menu_records=sum(m['recorder'] for m in data.values()),
          complete_menus_with_recorder_raw_bacon_alt_tavern_coin_tag=sum(m['menu_economy']['4443'] is not None for m in data.values()),
          recorder_raw_bacon_alt_tavern_coin_tag_distribution=dict(collections.Counter(m['menu_economy']['4443'] for m in data.values() if m['menu_economy']['4443'] is not None)),
          complete_menu_records_with_in_progress_positive=sum(1 in m['in_progress'] for m in data.values()),
          master_spell_offers=sum(TARGET in opts for _,_,opts in data),ordinary_spell_offers=sum(ORD in opts for _,_,opts in data),
          matching_ordered_old_major_option_tuples=sum(opts in old_major for _,_,opts in data) if t==9 else None)
    def witness(game,m):
     raw=m['raw_turn']; begin=m['at']; start=m['menu_economy']
     money=[e for e in game['economy'] if e['raw']==raw and e['ts']>=begin]
     end=next((n for n,e in enumerate(money) if e['tag']=='26' and e['after']==0),len(money))
     market=money[:end]
     ordinary=next((e for e in money[end+1:] if e['tag']=='26' and e['after']>0),None)
     moves=collections.defaultdict(list)
     for e in game['moved']:
      if e['raw']==raw and e['ts']>=begin and e['entity'] in m['option_entities']:
       moves[e['ts']].append(m['option_entities'][e['entity']])
     spends=[]
     for e in market:
      offered=moves[e['ts']]
      if e['tag']=='25' and e['before'] is not None and e['after']>e['before'] and len(offered)==1:
       spends.append(dict(at=e['ts'],offered_card=offered[0],debit=e['after']-e['before'],resources_used_after=e['after']))
     initial=start['26']-start['25'] if start['26'] is not None and start['25'] is not None else None
     # A tagged resource amount is counted as transaction-supported only on the same
     # T9 menu when an offered entity arrives in hand with a same-timestamp debit.
     corroborated=initial is not None and start['295'] in (None,0) and bool(spends) and sum(s['debit'] for s in spends)<=initial
     return dict(menu_time=begin,raw_turn=raw,initial_recorder_resources=start['26'],initial_recorder_resources_used=start['25'],
         initial_recorder_temporary_resources=start['295'],initial_raw_bacon_alt_tavern_coin=start['4443'],
         initial_raw_bacon_alt_tavern_coin_used=start['4444'],observed_resources_minus_used=initial,
         transaction_supported_opening_balance=initial if corroborated else None,matched_purchases=spends,
         restored_regular_recruit_resources=ordinary['after'] if ordinary else None,
         restored_regular_recruit_time=ordinary['ts'] if ordinary else None)
    econ={g:witness(doc,m) for g,(doc,m) in economics.items()}
    assert len(econ)==64 and len(by_turn[6])==67
    reported_groups=set(ench_sources)|set(ordinary_sources)
    report=dict(previous_gate={'status':old_gate['acceptance']['training_gate'],'unresolved':old_gate['acceptance']['unresolved_offer_ids'],
          'prior_power_log_major_menus':old_gate['power_logs']['by_turn']['9'],'prior_power_log_funded_investment_menus':old_gate['power_logs']['major_menus_after_confirmed_investment_purchase'],
          'prior_firestone_inputs':'Four population usage summaries only; their constituent games are not exposed, so source overlap with those aggregate usage counts cannot be resolved.',
          'verified_native_source_overlap_groups':known['native_overlap_groups'],'prior_gate_sha256':file_hash(P/'dec02-training-gate.json'),
          'anonymized_source_overlap_sha256':file_hash(OVER)},
        scan=dict(files=len(files),unique_game_sources=len(unique),game_elements=len(docs),
          file_hash_set_sha256=sha(''.join(sorted(digestlist)).encode()),mode_counts=dict(collections.Counter(g['mode'] for g in docs)),
          strict_solo_sources=len({g['source'] for g in solo}),
          strict_solo_reaching_round_9=len({g['source'] for g in solo if g['maxraw']>=17}),
          season_marked_sources=len({g['source'] for g in solo if g['season']}),
          absolute_dates_or_server_hotfix_in_game_headers=False),
        criteria=dict(mode='258741 ordinary solo GT_BATTLEGROUNDS, scenario 3459. Friendly excluded.',
           menu='Choice type 2 sourced by an entity resolved to BG34_BlackMarket; raw TURN=11 or 17; five distinct resolved merchandise entities, with an optional explicit exit. This export represents the original five offers without the separate exit option. Deduplicate exact repeats within each source lobby, controller and ordered option cards. Follow-up palettes with fewer options are excluded.',
           currency='BACON_ALT_TAVERN_COIN (4443) is a separate raw mechanic tag, not the number of spendable Chronum or an eligibility marker. Use matched recorder RESOURCES minus RESOURCES_USED at menu onset and same-clock positive used increments with a listed entity entering HAND as purchase corroboration. Later resource reinitialization is ordinary recruitment gold.',
           xml_safety='Streaming lxml target with no network, no DTD loading, and no entity expansion. No source names, account IDs, raw seeds, filenames or player entities retained.'),
        menu_counts={str(t):menu_summary(t) for t in by_turn},
        major_currency_audit=dict(complete_majors=len(econ),
           recorder_observed_resources_minus_used_distribution=dict(collections.Counter(v['observed_resources_minus_used'] for v in econ.values() if v['observed_resources_minus_used'] is not None)),
           transaction_supported_opening_balance_distribution=dict(collections.Counter(v['transaction_supported_opening_balance'] for v in econ.values() if v['transaction_supported_opening_balance'] is not None)),
           missing_transaction_supported_opening_balance=sum(v['transaction_supported_opening_balance'] is None for v in econ.values()),
           recorder_restored_regular_recruit_resources_distribution=dict(collections.Counter(v['restored_regular_recruit_resources'] for v in econ.values() if v['restored_regular_recruit_resources'] is not None)),
           balance_is_not_offer_eligibility=True,anonymous_control_examples={g:v for g,v in sorted(econ.items()) if g in reported_groups}),
        market_choice_records_by_raw_turn=[dict(raw_turn=k[0],recorder=k[1],complete=k[2],records=v) for k,v in sorted(raw_tavern_counts.items())],
        market_choice_shapes=[dict(raw_turn=k[0],choice_type=k[1],options=k[2],unresolved=k[3],skip=k[4],records=v)
                             for k,v in sorted(market_shapes.items())],
        exact_master_spell_literals=master_sources, exact_master_spell_dbf_126156_literals=numeric_sources,
        ordinary_spell_literal_sources=sum(any(k[0]==ORD for k in g['match']) for g in solo),
        related_enchantment_evidence=ench_sources, ordinary_thief_menu_and_discover_positive_control=ordinary_sources,
        previous_lobby_state=dict(known_recorder_tokens_held_in_memory=len(recorders),
            recorder_tokens_occurring_in_multiple_files=sum(v>1 for v in recorders.values()),
            max_recordings_per_recorder=max(recorders.values(),default=0),
            proven_adjacent_prior_warband_source_pairs=0,
            reason='Each Firestone document has a current lobby seed and timestamp, with no explicit preceding-lobby link or persisted warband snapshot. Matching owners across a winners-biased upload sample does not establish adjacency. Ordinary Thief options and the shared enchantment do not identify the immediately preceding lobby. No recording contained a direct, resolvable spell-sourced Ordinary Thief Discover choice.'),
        decision=dict(status='HOLD',reason='No proven ordinary Major menu containing BG34_Treasure_902 and no complete proven predecessor state for the requested cross-lobby boundary. The positive enchantment is a different entity; absence in these menus does not settle live availability, eligibility, or the hotfix policy. The frozen engine stays unchanged.'))
    verify_targeted_purchase(files, seengroups, report["major_currency_audit"])
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output.exists():
        if read(output) != json.loads(payload):
            raise ValueError("Separate output already exists with different contents")
    else:
        tmp = output.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf8")
        tmp.replace(output)
    print(json.dumps({k: report[k] for k in ("scan", "menu_counts", "decision")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True, help="Private directory of the authorized source XML files")
    parser.add_argument("--out", type=Path, required=True, help="Separate JSON output path")
    args = parser.parse_args()
    output = args.out.resolve()
    if output == FROZEN.resolve():
        parser.error("Use a separate JSON output path")
    run(args.xml.resolve(), output)


if __name__ == "__main__":
    main()
