"""Authenticated, epoch-checked export of accepted Nexus records."""
from __future__ import annotations
import json
import urllib.parse
import urllib.request
from paretosignal.collective.client import _NoRedirect,validate_endpoint,USER_AGENT
from paretosignal.collective.contracts import encode,validate_batch


class NexusReader:
    def __init__(self, endpoint, token, *, allow_loopback_http=False):
        self.endpoint=validate_endpoint(endpoint,allow_loopback_http=allow_loopback_http)
        if not isinstance(token,str) or len(token)!=43 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in token):raise ValueError('Invalid reader credential')
        self.token=token;self.opener=urllib.request.build_opener(_NoRedirect())

    def _get(self,path):
        req=urllib.request.Request(self.endpoint+path,headers={'Authorization':'Bearer '+self.token,'User-Agent':USER_AGENT})
        with self.opener.open(req,timeout=10) as response:
            data=response.read(1024*1024+1)
        if len(data)>1024*1024:raise ValueError('Oversized Nexus response')
        def pairs(items):
            result={}
            for key,value in items:
                if key in result:raise ValueError('Duplicate JSON key')
                result[key]=value
            return result
        def invalid(_):raise ValueError('Invalid number')
        try:return json.loads(data.decode('utf-8'),object_pairs_hook=pairs,parse_constant=invalid)
        except (UnicodeDecodeError,json.JSONDecodeError,RecursionError) as exc:raise ValueError('Invalid Nexus response') from exc

    def watermark(self):
        data=self._get('/v1/forge/watermark')
        if not isinstance(data,dict) or set(data)!={'privacy_epoch','eligibility_epoch','accepting','change_seq','batch_seq'} or any(type(data[k]) is not int or data[k]<0 for k in data):raise ValueError('Invalid Nexus watermark')
        return data

    def export(self):
        start=self.watermark();records=[];after=0
        while after<start['batch_seq']:
            path='/v1/forge/export?'+urllib.parse.urlencode({'after_seq':after,'through_seq':start['batch_seq'],'eligibility_epoch':start['eligibility_epoch'],'limit':20})
            page=self._get(path)
            if not isinstance(page,dict) or set(page)!={'eligibility_epoch','through_seq','records'} or page['eligibility_epoch']!=start['eligibility_epoch'] or page['through_seq']!=start['batch_seq'] or not isinstance(page['records'],list) or len(page['records'])>20:raise ValueError('Invalid export page')
            if not page['records']:break
            for row in page['records']:
                if not isinstance(row,dict) or set(row)!={'seq','installation_id','batch_id','source_tier','payload'} or type(row['seq']) is not int or not after<row['seq']<=start['batch_seq']:raise ValueError('Invalid export record')
                validate_batch(row['payload']);after=row['seq'];records.append(row)
                if len(records)>10000:raise ValueError('Export too large for pilot')
        end=self.watermark()
        if end['eligibility_epoch']!=start['eligibility_epoch'] or end['privacy_epoch']!=start['privacy_epoch']:raise ValueError('Nexus eligibility changed during export')
        return {'format':1,'watermark':start,'records':records}

    def assert_current(self,snapshot):
        current=self.watermark();prior=snapshot['watermark']
        if current['eligibility_epoch']!=prior['eligibility_epoch'] or current['privacy_epoch']!=prior['privacy_epoch']:raise ValueError('Nexus snapshot is stale; rebuild from a new export')
        return current
