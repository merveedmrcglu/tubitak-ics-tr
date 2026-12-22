import numpy as np
def event_stats(y,pred):
 e=np.diff(np.r_[0,y,0].astype(np.int8)); starts=np.flatnonzero(e==1);ends=np.flatnonzero(e==-1)-1
 detected=0;delays=[];covered=np.zeros(len(y),dtype=bool)
 for st,en in zip(starts,ends):
  covered[st:en+1]=True; hit=np.flatnonzero(pred[st:en+1])
  if len(hit):detected+=1;delays.append(int(hit[0]))
 # contiguous alarm segments outside any attack segment count as false alarm events
 a=np.diff(np.r_[0,pred,0].astype(np.int8));as_=np.flatnonzero(a==1);ae=np.flatnonzero(a==-1)-1
 false=0
 for st,en in zip(as_,ae):
  if not covered[st:en+1].any():false+=1
 return {'attacks':len(starts),'detected':detected,'missed':len(starts)-detected,'mean_delay_s':float(np.mean(delays)) if delays else None,'delays_s':delays,'false_alarm_events':false}

