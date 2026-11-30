#!/usr/bin/env python3
"""Run the flat Go2–Funny–DDDMR loop in one isolated local ROS domain."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/slam'))
from replay import stop


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map_run',type=Path,help='Funny native-profile mapping run')
    parser.add_argument('output',type=Path,help='new evidence directory')
    parser.add_argument('--x',type=float,default=.9)
    parser.add_argument('--y',type=float,default=0.)
    parser.add_argument('--domain',type=int,default=169)
    parser.add_argument('--performance', action='store_true', help='sample the integrated stack for 15 wall seconds')
    args=parser.parse_args()
    checkout=args.map_run.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(ROS_DOMAIN_ID=str(args.domain),ROS_LOCALHOST_ONLY='1',
                      ROS_LOG_DIR=str(out/'roslog'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    nav=ROOT/'tools/nav'
    slam=ROOT/'tools/slam'
    subprocess.run(['/usr/bin/python3',str(nav/'maps.py'),str(checkout/'data/map.pcd'),
                    str(out/'maps')],check=True)
    geometry=json.loads((out/'maps/geometry.json').read_text())
    a,b,c=geometry['floor_z_ax_by_c']
    z=a*args.x+b*args.y+c
    with ExitStack() as stack:
        def start(command,label):
            stream=stack.enter_context((out/(label+'.log')).open('w'))
            p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                               start_new_session=True)
            stack.callback(stop,p)
            return p
        start([sys.executable,str(slam/'funny_points.py')],'points')
        start(['/usr/bin/python3',str(slam/'funny.py'),'localization',str(checkout),
               '--nav','--native-points'],'localizer')
        start(['/usr/bin/python3',str(nav/'base_state.py'),'--ros-args','-p','use_sim_time:=true'],'base')
        start(['bash',str(nav/'start.sh'),str(out/'maps')],'dddmr')
        start(['ros2','launch','go2_mujoco_sim','simulation.launch.py','gui:=false','rviz:=false',
               'world:=flat','scan_hz:=20'],'sim')
        init=start(['/usr/bin/python3',str(slam/'funny.py'),'init',str(checkout)],'initial')
        if init.wait(timeout=30):
            raise RuntimeError('initial pose delivery failed')
        meter=None
        if args.performance:
            meter=start([sys.executable,str(ROOT/'tools/performance.py'),'observe',str(out/'performance'),
                         '--seconds','15','--wait-odom','/funny_odom','--root-pid',str(os.getpid())],'performance')
        result=start(['bash','-c',
                      'source /opt/ros/humble/setup.bash && source /home/bjc/WorkSpace/ws_NavTest02/install/local_setup.bash && exec /usr/bin/python3 "$@"',
                      'verify',str(nav/'verify_goal.py'),str(out/'goal.json'),'--x',str(args.x),
                      '--y',str(args.y),'--z',str(z)],'acceptance')
        if result.wait(timeout=200):
            raise RuntimeError(f'flat navigation failed; see {out}/acceptance.log')
        if meter is not None and meter.wait(timeout=35):
            raise RuntimeError('integrated performance measurement failed')
        print((out/'goal.json').read_text(),flush=True)


if __name__=='__main__':
    main()
