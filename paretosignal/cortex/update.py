"""Explicit signed-index update; never sends user or contribution credentials."""
from __future__ import annotations
import urllib.parse
import urllib.request
from .activation import verify_index
from paretosignal.collective.client import USER_AGENT

MAX_RESPONSE=5*1024*1024


def source_url(value, *, allow_loopback_http=False):
    if not isinstance(value,str) or len(value)>2048:raise ValueError('Invalid update source')
    p=urllib.parse.urlsplit(value)
    if p.username or p.password or p.query or p.fragment or not p.hostname or any(x in ('.','..') for x in p.path.split('/')):raise ValueError('Invalid update source')
    if p.scheme!='https' and not (allow_loopback_http and p.scheme=='http' and p.hostname in ('127.0.0.1','::1','localhost')):raise ValueError('HTTPS required except explicit local testing')
    return value.rstrip('/')


class _AssetRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, source_host):self.source_host=source_host
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        p=urllib.parse.urlsplit(newurl)
        allowed={self.source_host,'objects.githubusercontent.com','release-assets.githubusercontent.com','github-releases.githubusercontent.com'}
        if p.scheme!='https' or p.hostname not in allowed or p.username or p.password:raise ValueError('Untrusted update redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def check_update(outbox,store,source,*,allow_loopback_http=False,opener=None):
    """Fetch a verified signed index then its named asset; atomically activate."""
    status=outbox.status()
    if status['mode'] not in ('receive_only','contribute'):raise ValueError('Enable receive-only or contribution mode before checking updates')
    base=source_url(source,allow_loopback_http=allow_loopback_http)
    parsed=urllib.parse.urlsplit(base);transport=opener or urllib.request.build_opener(_AssetRedirect(parsed.hostname))
    def get(path):
        req=urllib.request.Request(base+'/'+path,headers={'Accept':'application/json','User-Agent':USER_AGENT},method='GET')
        with transport.open(req,timeout=10) as response:
            body=response.read(MAX_RESPONSE+1)
        if len(body)>MAX_RESPONSE:raise ValueError('Update response too large')
        return body
    index_raw=get('index.json');index=verify_index(index_raw,store.keys)
    sequence=index['active_sequence']
    if sequence==0:return store.activate(index_raw)
    body=get(f'cesr-intelligence-pilot-{sequence}.json')
    return store.activate(index_raw,body)
