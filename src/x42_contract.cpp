// Keep, retire or buy under the same annual price with a refund on surrender.
#include <algorithm>
#include <array>
#include <cmath>
constexpr int years=16, sizes=4, prices_n=6, metrics=5;
constexpr double crf=0.1128;
constexpr int keep=-2, retire=-1;
constexpr std::array<double,prices_n> prices{100,200,300,400,600,900};

static double refund(double share, double instalment, int age, int left) {
    return share*instalment*std::max(0,std::min(10-age,left));
}

extern "C" int contract_plan(const double* quote, const double* cap, double level, double slope,
                              int length, int held, int age, int refundable, double price, double share) {
    double installed[sizes][years+1]{}, empty=0., original=0.;
    double factor[2*years+1]{};
    for(int a=0;a<=age+length;++a)
        factor[a]=1.-std::clamp(level+slope*a,-1.,1.);
    for(int k=length-1;k>=0;--k) {
        int left=length-k, exit_action=retire;
        double best_exit=empty;
        for(int s=0;s<sizes;++s) {
            double buy=std::max(0.,quote[s]*factor[0])-price*crf*cap[s]*std::min(10,left)+installed[s][1];
            if(buy>best_exit) { best_exit=buy; exit_action=s; }
        }
        if(held>=0) {
            double credit=refundable ? refund(share,price*crf*cap[held],age+k,left) : 0.;
            double retain=std::max(0.,quote[held]*factor[age+k])+original;
            if(k==0) return retain>=best_exit+credit ? keep : exit_action;
            original=std::max(retain,best_exit+credit);
        }
        if(k==0) return exit_action;
        for(int s=0;s<sizes;++s)
            for(int a=0;a<=k;++a)
                installed[s][a]=std::max(std::max(0.,quote[s]*factor[a])+installed[s][a+1],
                                         best_exit+refund(share,price*crf*cap[s],a,left));
        empty=best_exit;
    }
    return retire;
}

extern "C" void contract_score(int homes, int rules, const int* install, const int* initial,
    const double* cap, const double* quotes, const double* truth, const double* assets,
    const double* empties, const double* originals, const double* levels, const double* slopes,
    double share, double* output) {
    for(int h=0;h<homes;++h) {
        auto real=[&](int t,int s,int a){return truth[((h*years+t)*sizes+s)*years+a];};
        for(int p=0;p<prices_n;++p) {
            auto value=[&](int t,int s,int a){return assets[(((h*prices_n+p)*(years+1)+t)*sizes+s)*(years+1)+a];};
            const double* empty=empties+(h*prices_n+p)*(years+1);
            const double* orig=originals+(h*prices_n+p)*(years+1);
            for(int r=0;r<rules;++r) {
                const int first=install[h]+1;
                int s=initial[h], bought=install[h];
                bool purchased=false;
                double* row=output+((h*prices_n+p)*rules+r)*metrics;
                std::fill(row,row+metrics,0.);
                for(int t=first;t<years;++t) {
                    int age=s>=0?t-bought:0, left=years-t;
                    int act=contract_plan(quotes+(h*years+t-1)*sizes,cap,levels[t],
                        slopes[(h*rules+r)*years+t],left,s,age,purchased,prices[p],share);
                    double credit=s>=0 && purchased ? refund(share,prices[p]*crf*cap[s],age,left) : 0.;
                    if(act>=0) {
                        double cost=prices[p]*crf*cap[act]*std::min(10,left);
                        double buy=real(t,act,0)-cost+credit+value(t+1,act,1);
                        if(s>=0) {
                            double retain=real(t,s,age)+(purchased?value(t+1,s,age+1):orig[t+1]);
                            if(retain>buy+1e-6) row[3]+=1.;
                        }
                        row[1]+=cost-credit; row[2]+=1.;
                        purchased=true; s=act; bought=t;
                    } else if(act==retire) {
                        row[1]-=credit; s=-1; purchased=false;
                    }
                    if(s>=0) row[0]+=real(t,s,t-bought);
                    if(t==3) {
                        double continuation=s<0 ? empty[t+1] : (purchased?value(t+1,s,t+1-bought):orig[t+1]);
                        row[4]=row[0]-row[1]+continuation-orig[first];
                    }
                }
            }
        }
    }
}
