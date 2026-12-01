#pragma once
#include <filesystem>
#include <string>
#include <utility>
#include <vector>
namespace final_adam {
// Small native vector-PDF renderer. No interpreter or plotting library is used.
class Figure {
public:
    Figure(double width, double height);
    void line(double x1,double y1,double x2,double y2,const std::string& color="0 0 0",double width=0.8);
    void text(double x,double y,const std::string& value,double size=10,const std::string& color="0 0 0");
    void rectangle(double x,double y,double width,double height,const std::string& color="0 0 0");
    void dot(double x,double y,const std::string& color,double radius=1.8);
    void save(const std::filesystem::path& path) const;
private:
    double width_,height_;
    std::string drawing_;
};
struct Plot {
    Figure& pdf;
    double x,y,width,height,xmin,xmax,ymin,ymax;
    bool logx=false,logy=false;
    bool categorical=false;
    std::pair<double,double> position(double px,double py) const;
    void axes(const std::string& title,const std::string& xlabel,const std::string& ylabel) const;
    void series(const std::vector<std::pair<double,double>>& points,const std::string& color,bool markers=false) const;
};
}
