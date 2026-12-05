"""Controlled English display vocabulary; source evidence remains unchanged."""
from __future__ import annotations
import re

OPERATION_NAMES = {
    '定位中心': 'Spot drilling', '钻孔': 'Drilling', '钻盲孔': 'Blind-hole drilling',
    '精加工孔': 'Hole finishing', '精铰': 'Precision reaming', '孔珩磨': 'Hole honing',
    '通槽粗铣': 'Through-slot rough milling', '通槽精铣': 'Through-slot finish milling',
    '槽粗铣': 'Slot rough milling', '槽精铣': 'Slot finish milling',
    '型腔粗铣': 'Pocket rough milling', '型腔精铣': 'Pocket finish milling',
    '通道粗铣': 'Passage rough milling', '通道精铣': 'Passage finish milling',
    '台阶粗铣': 'Step rough milling', '台阶精铣': 'Step finish milling',
    '基准/平面粗铣': 'Datum/plane rough milling', '基准/平面精铣': 'Datum/plane finish milling',
    '平面磨削': 'Surface grinding', '倒角铣削': 'Chamfer milling',
    '圆角轮廓精铣': 'Fillet contour finishing', '环槽精铣': 'Groove finish milling',
    '圆柱面精加工': 'Cylindrical surface finishing', '锥面精加工': 'Conical surface finishing',
    '曲面精加工': 'Freeform surface finishing', '语义目标面精加工': 'Semantic target surface finishing',
}

REVIEW_TERMS = {
    '半精孔前序':'Preliminary hole machining before semifinishing',
    '直径':'Diameter', '长径比':'Length-to-diameter ratio', '顶角':'Point angle',
    '横刃':'Chisel edge', '内冷':'Internal coolant', '材料组':'Material group',
    '刃数':'Flute count', '刃长':'Cutting length', '涂层':'Coating', '刀具悬伸':'Tool overhang',
    '刀尖圆角':'Corner radius', '刀片牌号':'Insert grade', '刀片几何':'Insert geometry',
    '主偏角':'Principal cutting-edge angle','冷却':'Coolant','刀尖跳动':'Tool-tip runout',
    '刀片槽型':'Insert chipbreaker geometry','切入角':'Entering angle','圆角半径':'Corner radius',
    '悬伸':'Overhang','有效直径':'Effective diameter','槽型':'Flute geometry',
    '直径公差':'Diameter tolerance','螺旋角':'Helix angle','角度':'Angle',
    '预孔余量':'Pre-hole allowance','齿数':'Tooth count',
    '待录入实验室资产 立式/卧式珩磨机候选':'Vertical/horizontal honing machine candidate; laboratory asset pending',
    '待录入实验室资产 平面磨床候选':'Surface grinding machine candidate; laboratory asset pending',
    '麻花钻/可转位钻':'Twist drill / indexable drill', '整体硬质合金立铣刀':'Solid carbide end mill',
    '定心钻/倒角刀/锪钻候选族':'Spot drill / chamfer cutter / countersink candidate family',
    '珩磨条':'Honing stones', '平面磨削砂轮':'Surface grinding wheel',
    '机用铰刀':'Machine reamer', '可转位面铣刀':'Indexable face mill',
    '高效去除余量并为半精/精加工保留均匀余量':'Remove stock efficiently and retain uniform allowance for subsequent finishing',
    '在稳定装夹和刀具状态下控制最终尺寸/轮廓':'Control final dimensions and profiles under stable fixturing and tool conditions',
    '改善孔的圆度、圆柱度与交叉网纹表面':'Improve hole roundness, cylindricity and crosshatch texture',
    '精化平面尺寸、平面度与表面纹理':'Refine planar dimensions, flatness and surface texture',
    '降低后续钻头偏斜，不能单独保证最终孔精度':'Reduce subsequent drill deflection; this operation alone does not guarantee final hole accuracy',
    '钻后去除小余量，改善孔尺寸、形状和表面质量':'Remove a small allowance after drilling to improve hole size, form and surface quality',
    '刀纹、让刀、振纹、接刀台阶':'Tool marks, tool deflection, chatter and pass-transition steps',
    '周期性刀纹、走刀接痕、刀具跳动造成多峰纹理、颤振波纹':'Periodic tool marks, pass transitions, runout-induced multimodal texture and chatter waviness',
    '侧壁锥度、底面接刀痕、刀具挠曲导致槽宽漂移':'Wall taper, floor pass marks and slot-width drift caused by tool deflection',
    '交叉角不当、局部过珩、入口喇叭口、磨粒嵌入':'Incorrect crosshatch angle, local overhoning, bellmouth and embedded abrasives',
    '单向磨痕、砂轮跳动波纹、磨削烧伤、热变形':'Directional grinding marks, wheel-runout waviness, grinding burn and thermal deformation',
    '螺旋进给纹、入口毛刺、出口崩边、轴线漂移':'Helical feed marks, entry burrs, exit breakout and axis drift',
    '倒角宽度不均、入口毛刺、刀尖跳动纹':'Uneven chamfer width, entry burrs and tool-tip runout marks',
    '喇叭口、锥度、颤纹、积屑瘤拉伤':'Bellmouth, taper, chatter marks and built-up-edge scoring',
    'CMM/轮廓仪；Ra 要求用轮廓法或面形貌测量':'CMM / profilometer; evaluate Ra by profile or areal topography measurement',
    '目视/位置首检，最终位置精度由后续孔加工与基准体系保证':'Visual and first-article position checks; subsequent hole machining and the datum system establish final position accuracy',
    '气动量仪/内径比较仪；形状要求用圆度仪或 CMM':'Air gauge / bore comparator; evaluate form with a roundness instrument or CMM',
    '倒角规/影像测量；功能边去毛刺复检':'Chamfer gauge / optical measurement; reinspect deburred functional edges',
    '余量、基准和变形趋势检查':'Inspect allowance, datums and deformation trends',
    '槽宽/槽深量规或 CMM；密封槽增加轮廓与粗糙度检查':'Slot-width/depth gauge or CMM; add profile and roughness checks for sealing grooves',
    '气动量仪、圆度/圆柱度仪、表面轮廓参数与平台珩磨参数':'Air gauge, roundness/cylindricity instrument, surface-profile parameters and plateau-honing parameters',
    '平面度/CMM、粗糙度、烧伤检测；关键件增加残余应力或金相抽检':'Flatness/CMM, roughness and grinding-burn inspection; add sampled residual-stress or metallographic checks for critical parts',
    '塞规/内径量仪；位置度关键孔增加坐标测量':'Plug gauge / bore gauge; add coordinate measurement for position-critical holes',
}


def contains_cjk(value: str) -> bool:
    return bool(re.search(r'[\u3400-\u9fff]', value))


def display_name(value: str, fallback: str = 'Source description available in evidence') -> str:
    vocabulary = {**OPERATION_NAMES, **REVIEW_TERMS, '按倒角尺寸': 'According to chamfer dimensions',
                  '待核定': 'Pending verification'}
    return vocabulary.get(value, fallback if contains_cjk(value) else value)


def capp_markdown(plan: dict) -> str:
    lines = ['# Evidence-constrained process plan', '',
             f"Material: {display_name(str(plan.get('material', 'Not specified')))}", '',
             'Research candidate: resource selection and cutting windows require engineering validation.', '',
             '| No. | Setup | Feature | Process | Faces | Requirements |',
             '|---:|---|---|---|---|---|']
    for op in plan.get('operations', []):
        ids = ', '.join(str(row['pmi_id']) for row in op.get('pmi_to_guarantee', []))
        lines.append(f"| {op['operation_no']} | {op['setup_id']} | {op['feature_id']} | "
                     f"{display_name(op['operation'])} | {op['face_ids']} | {ids} |")
    lines += ['', 'AP242 supplies design authority; QIF supplies linked quality semantics.',
              'Predictive SMS and virtual metrology are numerical estimates, not physical measurements.']
    return '\n'.join(lines)
