#include "figure.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
namespace final_adam {
namespace {
std::string number(double v) { std::ostringstream out;out<<std::fixed<<std::setprecision(4)<<v;return out.str(); }
std::string escaped(const std::string& s) {
    std::string out;for(char c:s) { if(c=='('||c==')'||c=='\\')out+='\\';out+=c; }return out;
}
std::string tick(double v,bool log) {
    std::ostringstream out;
    if(log)out<<"1e"<<std::lround(std::log10(v));
    else if(std::abs(v)>=1000)out<<std::setprecision(3)<<v/1000<<'k';
    else out<<std::setprecision(3)<<v;
    return out.str();
}
}
Figure::Figure(double w,double h):width_(w),height_(h) {}
void Figure::line(double a,double b,double c,double d,const std::string& color,double width) {
    drawing_+=color+" RG "+number(width)+" w "+number(a)+" "+number(b)+" m "+number(c)+" "+number(d)+" l S\n";
}
void Figure::text(double x,double y,const std::string& s,double size,const std::string& color) {
    drawing_+="BT /F1 "+number(size)+" Tf "+color+" rg "+number(x)+" "+number(y)+" Td ("+escaped(s)+") Tj ET\n";
}
void Figure::rectangle(double x,double y,double w,double h,const std::string& color) {
    drawing_+=color+" RG 0.8 w "+number(x)+" "+number(y)+" "+number(w)+" "+number(h)+" re S\n";
}
void Figure::dot(double x,double y,const std::string& color,double r) {
    drawing_+=color+" rg "+number(x-r)+" "+number(y-r)+" "+number(2*r)+" "+number(2*r)+" re f\n";
}
void Figure::save(const std::filesystem::path& path) const {
    std::ofstream out(path,std::ios::binary);if(!out)throw std::runtime_error("cannot write figure");
    out<<"%PDF-1.4\n";
    std::vector<std::string> objects={
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+number(width_)+" "+number(height_)+"] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        "<< /Length "+std::to_string(drawing_.size())+" >>\nstream\n"+drawing_+"endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"};
    std::vector<std::streamoff> offsets;
    for(std::size_t i=0;i<objects.size();++i) {
        offsets.push_back(out.tellp());out<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";
    }
    auto xref=out.tellp();out<<"xref\n0 6\n0000000000 65535 f \n";
    for(auto offset:offsets)out<<std::setw(10)<<std::setfill('0')<<offset<<" 00000 n \n";
    out<<"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";
    if(!out)throw std::runtime_error("figure write failed");
}
std::pair<double,double> Plot::position(double a,double b) const {
    auto transform=[](double v,bool log){return log ? std::log10(v) : v;};
    double xx=(transform(a,logx)-transform(xmin,logx))/(transform(xmax,logx)-transform(xmin,logx));
    double yy=(transform(b,logy)-transform(ymin,logy))/(transform(ymax,logy)-transform(ymin,logy));
    return {x+width*xx,y+height*yy};
}
void Plot::axes(const std::string& title,const std::string& xlabel,const std::string& ylabel) const {
    pdf.rectangle(x,y,width,height);
    pdf.text(x,y+height+15,title,13);
    pdf.text(x+width*.20,y-30,xlabel,11);
    // Horizontal label above each panel avoids tiny rotated text in the report.
    pdf.text(x,y+height+3,ylabel,10,"0.3 0.3 0.3");
    auto ticks=[&](double lo,double hi,bool log,bool horizontal) {
        std::vector<double> values;
        if(log) {
            int first=static_cast<int>(std::ceil(std::log10(lo)));
            int last=static_cast<int>(std::floor(std::log10(hi)));
            int step=std::max(1,(last-first+5)/6);
            for(int t=first;t<=last;t+=step)values.push_back(std::pow(10,t));
        } else for(int i=0;i<=4;++i)values.push_back(lo+(hi-lo)*i/4);
        for(double value:values) {
            auto p=position(horizontal?value:xmin,horizontal?ymin:value);
            if(horizontal) {pdf.line(p.first,y,p.first,y+height,"0.88 0.88 0.88",.3);pdf.text(p.first-9,y-13,tick(value,log),10);}
            else {pdf.line(x,p.second,x+width,p.second,"0.88 0.88 0.88",.3);pdf.text(x-40,p.second-3,tick(value,log),10);}
        }
    };
    if(!categorical)ticks(xmin,xmax,logx,true);
    ticks(ymin,ymax,logy,false);
}
void Plot::series(const std::vector<std::pair<double,double>>& points,const std::string& color,bool markers) const {
    bool previous=false;std::pair<double,double> last;
    for(auto point:points) {
        if(!std::isfinite(point.first)||!std::isfinite(point.second)||point.first<xmin||point.first>xmax||point.second<ymin||point.second>ymax){previous=false;continue;}
        auto p=position(point.first,point.second);
        if(previous)pdf.line(last.first,last.second,p.first,p.second,color,.8);
        if(markers)pdf.dot(p.first,p.second,color,1.5);
        last=p;previous=true;
    }
}
}
