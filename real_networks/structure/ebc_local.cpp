#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <charconv>
#include <cctype>
#include <limits>
using namespace std;
using U=uint32_t; using L=uint64_t; using Edge=pair<U,U>; using Clock=chrono::steady_clock;
double elapsed(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
struct Graph {
 vector<string> ids; vector<L> outp, inp; vector<U> out, in;
 U n() const{return ids.size();} L m() const{return out.size();}
 bool edge(U u,U v) const{return binary_search(out.begin()+outp[u],out.begin()+outp[u+1],v);}
};
Graph build(vector<string> ids, vector<Edge>& e){
 Graph g;g.ids=move(ids);U n=g.n();sort(e.begin(),e.end());e.erase(unique(e.begin(),e.end()),e.end());
 g.outp.assign(L(n)+1,0);g.inp.assign(L(n)+1,0);
 for(auto [u,v]:e){++g.outp[u+1];++g.inp[v+1];}
 partial_sum(g.outp.begin(),g.outp.end(),g.outp.begin());partial_sum(g.inp.begin(),g.inp.end(),g.inp.begin());
 g.out.resize(e.size());g.in.resize(e.size());auto p=g.inp;
 L j=0;for(auto [u,v]:e){g.out[j++]=v;g.in[p[v]++]=u;}return g;
}
struct InputStats { L rows=0, loops=0, duplicates=0; };
Graph load(const string& path, InputStats& stats, bool skip_header){
 ifstream f(path); if(!f)throw runtime_error("Cannot open "+path);
 // Most SNAP networks have small IDs. Keep a fast numeric lookup for
 // these, and a string lookup for IDs larger than uint64_t. Preserve
 // canonical decimal IDs for output and deterministic numeric tie-breaking.
 vector<string> ids; vector<Edge> e; unordered_map<L,U> ix;
 unordered_map<string,U> big_ix; string line; L lineno=0;
 auto next_id=[&](){if(ids.size()>=UINT32_MAX)throw runtime_error("Too many vertices for uint32 IDs");return static_cast<U>(ids.size());};
 auto id=[&](const char* a,const char* b){
 while(b-a>1 && *a=='0')++a;
 L x=0;auto r=from_chars(a,b,x);
 if(r.ec==errc() && r.ptr==b){auto it=ix.find(x);if(it!=ix.end())return it->second;
 U k=next_id();ids.emplace_back(a,b);ix.emplace(x,k);return k;}
 if(r.ec!=errc::result_out_of_range)throw runtime_error("Invalid node ID");
 string key(a,b);auto it=big_ix.find(key);if(it!=big_ix.end())return it->second;
 U k=next_id();ids.push_back(key);big_ix.emplace(move(key),k);return k;
 };
 auto fail=[&](){throw runtime_error(path+":"+to_string(lineno)+": expected two nonnegative integer node IDs separated by whitespace; use --skip-first-row only for an actual header");};
 while(getline(f,line)){++lineno;
 if(lineno==1 && line.compare(0,3,"\xEF\xBB\xBF")==0)line.erase(0,3);
 const char* p=line.data();const char* end=p+line.size();
 auto ws=[&](){while(p<end&&isspace(static_cast<unsigned char>(*p)))++p;};
 ws();if(p==end||*p=='#'||*p=='%')continue;
 if(skip_header){skip_header=false;continue;}
 auto digits=[&](){const char* start=p;while(p<end&&*p>='0'&&*p<='9')++p;if(start==p)fail();return start;};
 const char* a=digits();const char* ae=p;if(p==end||!isspace(static_cast<unsigned char>(*p)))fail();ws();
 const char* b=digits();const char* be=p;ws();if(p!=end&&*p!='#'&&*p!='%')fail();
 U u=id(a,ae),v=id(b,be);++stats.rows;if(u!=v)e.emplace_back(u,v);else ++stats.loops;
 if(stats.rows%10000000==0)cerr<<"Read "<<stats.rows<<" edge rows\n";
 }
 if(f.bad())throw runtime_error("Read error: "+path);
 ix.clear();ix.rehash(0);big_ix.clear();big_ix.rehash(0);auto g=build(move(ids),e);stats.duplicates=stats.rows-stats.loops-g.m();
 cerr<<"rows="<<stats.rows<<" self_loops="<<stats.loops<<" duplicates="<<stats.duplicates<<" n="<<g.n()<<" m="<<g.m()<<"\n";return g;
}
struct Peel {vector<uint8_t> alive;vector<L> rounds; L n=0,m=0;double seconds=0;};
Peel peel(const Graph&g,bool degree_only){auto start=Clock::now();U n=g.n();Peel r;r.alive.assign(n,1);vector<U> din(n),dout(n),candidates(n),dead,next;vector<uint8_t> marked(n,0);iota(candidates.begin(),candidates.end(),0);
 for(U v=0;v<n;++v){din[v]=g.inp[v+1]-g.inp[v];dout[v]=g.outp[v+1]-g.outp[v];}
 auto zero=[&](U v){if(!din[v]||!dout[v])return true;if(degree_only)return false;
 for(L i=g.inp[v];i<g.inp[v+1];++i){U u=g.in[i];if(!r.alive[u])continue;
 for(L j=g.outp[v];j<g.outp[v+1];++j){U w=g.out[j];if(r.alive[w]&&u!=w&&!g.edge(u,w))return false;}}
 return true;};
 while(!candidates.empty()){
 dead.clear();for(U v:candidates)if(r.alive[v]&&zero(v))dead.push_back(v);if(dead.empty())break;
 r.rounds.push_back(dead.size());for(U v:dead)r.alive[v]=0;next.clear();
 auto add=[&](U x){if(r.alive[x]&&!marked[x]){marked[x]=1;next.push_back(x);}};
 for(U v:dead){for(L i=g.inp[v];i<g.inp[v+1];++i){U u=g.in[i];if(r.alive[u]){--dout[u];add(u);}}
 for(L i=g.outp[v];i<g.outp[v+1];++i){U w=g.out[i];if(r.alive[w]){--din[w];add(w);}}}
 for(U x:next)marked[x]=0;candidates.swap(next);
 }
 for(U v=0;v<n;++v)if(r.alive[v]){++r.n;r.m+=dout[v];}r.seconds=elapsed(start);return r;
}
Graph induced(const Graph&g,const Peel&r,vector<U>& old){vector<string> ids;vector<U> map(g.n(),UINT32_MAX);vector<Edge> es;es.reserve(r.m);ids.reserve(r.n);old.reserve(r.n);
 for(U v=0;v<g.n();++v)if(r.alive[v]){map[v]=ids.size();ids.push_back(g.ids[v]);old.push_back(v);}
 for(U u:old)for(L j=g.outp[u];j<g.outp[u+1];++j){U v=g.out[j];if(r.alive[v])es.emplace_back(map[u],map[v]);}
 return build(move(ids),es);
}
vector<U> sample(U n,U k,L seed){vector<U>s(n);iota(s.begin(),s.end(),0);if(k&&k<n){mt19937_64 rng(seed);for(U i=0;i<k;++i){uniform_int_distribution<U>d(i,n-1);swap(s[i],s[d(rng)]);}s.resize(k);}return s;}
struct Scores{vector<double>b;double seconds=0;U sources=0;};
Scores brandes(const Graph&g,U k,L seed){auto t=Clock::now();U n=g.n();Scores r;r.b.assign(n,0);auto sources=sample(n,k,seed);r.sources=sources.size();vector<int> d(n,-1);vector<double> sig(n),delta(n);vector<U> q;q.reserve(n);
 U completed=0;for(U s:sources){q.clear();q.push_back(s);d[s]=0;sig[s]=1;delta[s]=0;
 for(size_t i=0;i<q.size();++i){U v=q[i];for(L j=g.outp[v];j<g.outp[v+1];++j){U w=g.out[j];if(d[w]<0){d[w]=d[v]+1;sig[w]=0;delta[w]=0;q.push_back(w);}if(d[w]==d[v]+1)sig[w]+=sig[v];}}
 for(size_t i=q.size();i>0;){U w=q[--i];if(!isfinite(sig[w]))throw runtime_error("Shortest-path count overflow");if(w!=s){double c=(1+delta[w])/sig[w];for(L j=g.inp[w];j<g.inp[w+1];++j){U v=g.in[j];if(d[v]==d[w]-1)delta[v]+=sig[v]*c;}r.b[w]+=delta[w];}}
 for(U v:q)d[v]=-1;
 if(++completed%64==0 || completed==r.sources)cerr<<"Brandes: "<<completed<<"/"<<r.sources<<" sources\n";
 }
 if(r.sources)for(double&v:r.b)v*=double(n)/r.sources;r.seconds=elapsed(t);return r;
}
vector<U> order(const vector<double>&b,const vector<string>&ids){vector<U> v(b.size());iota(v.begin(),v.end(),0);sort(v.begin(),v.end(),[&](U a,U c){if(b[a]!=b[c])return b[a]>b[c];if(ids[a].size()!=ids[c].size())return ids[a].size()<ids[c].size();return ids[a]<ids[c];});return v;}
vector<double> ranks(const vector<double>&b,const vector<string>&ids){auto o=order(b,ids);vector<double> r(b.size());for(size_t i=0;i<o.size();){size_t j=i+1;while(j<o.size()&&b[o[j]]==b[o[i]])++j;double rank=(i+1+j)/2.0;for(size_t t=i;t<j;++t)r[o[t]]=rank;i=j;}return r;}
double spearman(const vector<double>&a,const vector<double>&b,const vector<string>&ids){if(a.size()<2)return NAN;auto x=ranks(a,ids),y=ranks(b,ids);double mu=(a.size()+1)/2.0,xy=0,xx=0,yy=0;for(size_t i=0;i<x.size();++i){double p=x[i]-mu,q=y[i]-mu;xy+=p*q;xx+=p*p;yy+=q*q;}return xx&&yy?xy/sqrt(xx*yy):NAN;}
void attack(const Graph&g,const vector<U>& sources,const vector<U>& removed,const vector<uint8_t>& endpoints,L& full,L& core){vector<uint8_t> blocked(g.n(),0);for(U v:removed)blocked[v]=1;vector<U> seen(g.n(),0),q;q.reserve(g.n());U stamp=0;full=core=0;
 for(U s:sources){if(blocked[s])continue;++stamp;q.clear();q.push_back(s);seen[s]=stamp;L c=0;for(size_t i=0;i<q.size();++i){U u=q[i];if(u!=s&&endpoints[u])++c;for(L j=g.outp[u];j<g.outp[u+1];++j){U v=g.out[j];if(!blocked[v]&&seen[v]!=stamp){seen[v]=stamp;q.push_back(v);}}}full+=q.size()-1;core+=c;}}
int main(int argc,char**argv){try{
 if(argc<4){cerr<<"Usage: ebc_local edges.txt output_prefix sources [seed=1] [attack_sources=0] [skip_header=0]\n sources: -1 structural only; 0 exact all-source; positive sampled.\n";return 2;}
 string pre=argv[2];int k=stoi(argv[3]);L seed=argc>4?stoull(argv[4]):1;U ak=argc>5?stoul(argv[5]):0;if(k< -1)throw runtime_error("invalid sources");
 InputStats stats;auto g=load(argv[1],stats,argc>6&&stoi(argv[6])!=0);auto p=peel(g,false),d=peel(g,true);for(U v=0;v<g.n();++v)if(p.alive[v]&&!d.alive[v])throw runtime_error("core subset failure");
 ofstream st(pre+"_structure.csv");st<<"n,m,core_n,core_m,degree_core_n,degree_core_m,rounds,node_removed_fraction,edge_removed_fraction,filter_s,degree_filter_s,input_rows,self_loops,duplicate_edges,extra_removed_nodes,extra_removed_edges\n"<<setprecision(12)<<g.n()<<','<<g.m()<<','<<p.n<<','<<p.m<<','<<d.n<<','<<d.m<<','<<p.rounds.size()<<','<<(g.n()?1-double(p.n)/g.n():0)<<','<<(g.m()?1-double(p.m)/g.m():0)<<','<<p.seconds<<','<<d.seconds<<','<<stats.rows<<','<<stats.loops<<','<<stats.duplicates<<','<<d.n-p.n<<','<<d.m-p.m<<'\n';st.close();
 ofstream rr(pre+"_rounds.csv");rr<<"round,removed\n";for(size_t i=0;i<p.rounds.size();++i)rr<<i+1<<','<<p.rounds[i]<<'\n';rr.close();
 cerr<<"core_n="<<p.n<<" core_m="<<p.m<<" filter_s="<<p.seconds<<"\n";
 if(k==-1)return 0;
 vector<U> old;auto t=Clock::now();auto h=induced(g,p,old);double build_s=elapsed(t);
 auto b=brandes(g,k,seed),e=brandes(h,k,seed+1000003);vector<double> ee(g.n(),0),bb;bb.reserve(h.n());for(U i=0;i<h.n();++i){ee[old[i]]=e.b[i];bb.push_back(b.b[old[i]]);if(b.sources==g.n()&&e.sources==h.n()&&e.b[i]>b.b[old[i]]+1e-7*max(1.,b.b[old[i]]))throw runtime_error("exact score bound failure");}
 auto bo=order(b.b,g.ids),eo=order(ee,g.ids);U K=20;bool valid=g.n()>=K&&count_if(b.b.begin(),b.b.end(),[](double x){return x>0;})>=K&&count_if(ee.begin(),ee.end(),[](double x){return x>0;})>=K;U overlap=0;if(valid)for(U i=0;i<K;++i)overlap+=find(bo.begin(),bo.begin()+K,eo[i])!=bo.begin()+K;
 ofstream met(pre+"_ranking.csv");met<<"seed,bc_sources,ebc_sources,bc_s,core_build_s,core_bc_s,ebc_total_s,timing_ratio,top20_overlap,spearman_backbone,exact_both\n"<<setprecision(12)<<seed<<','<<b.sources<<','<<e.sources<<','<<b.seconds<<','<<build_s<<','<<e.seconds<<','<<p.seconds+build_s+e.seconds<<','<<b.seconds/(p.seconds+build_s+e.seconds)<<',';if(valid)met<<overlap/20.;met<<',';double rho=spearman(bb,e.b,h.ids);if(isfinite(rho))met<<rho;met<<','<<(b.sources==g.n()&&e.sources==h.n())<<'\n';met.close();
 ofstream top(pre+"_top20.csv");top<<"rank,BC_node,BC_score,EBC_node,EBC_score\n"<<setprecision(17);for(U i=0;i<min<U>(K,g.n());++i)top<<i+1<<','<<g.ids[bo[i]]<<','<<b.b[bo[i]]<<','<<g.ids[eo[i]]<<','<<ee[eo[i]]<<'\n';top.close();
 // Optional attack evaluation: same independent sources within each endpoint population for both rankings.
 // Fixed original endpoint denominator; deleted endpoints count as unreachable. Paths may traverse all surviving nodes.
 if(ak&&valid){ofstream at(pre+"_attack.csv");at<<"population,removed_count,source_count,baseline_reachable_fraction,BC_reachable_fraction,EBC_reachable_fraction\n"<<setprecision(12);
 for(int pop=0;pop<2;++pop){auto ss=sample(pop?h.n():g.n(),ak,seed+2000003+pop);if(pop)for(U&u:ss)u=old[u];L a0,c0;attack(g,ss,{},p.alive,a0,c0);double denom=double(ss.size())*((pop?h.n():g.n())-1);if(denom<=0)continue;
 for(U x:{1u,5u,10u,20u}){vector<U> br(bo.begin(),bo.begin()+x),er(eo.begin(),eo.begin()+x);L ab,cb,ae,ce;attack(g,ss,br,p.alive,ab,cb);attack(g,ss,er,p.alive,ae,ce);at<<(pop?"backbone":"all")<<','<<x<<','<<ss.size()<<','<<(pop?c0:a0)/denom<<','<<(pop?cb:ab)/denom<<','<<(pop?ce:ae)/denom<<'\n';}}
 }
 cerr<<"BC sources="<<b.sources<<" EBC sources="<<e.sources<<" completed\n";return 0;
 }catch(const exception&e){cerr<<e.what()<<'\n';return 1;}}
