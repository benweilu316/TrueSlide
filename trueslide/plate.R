# Native microscopy raster layers with the shared 16-point publication theme.
deps <- c("ggplot2","grid","jsonlite","ragg","png","systemfonts")
if (!all(vapply(deps, requireNamespace, logical(1), quietly = TRUE))) quit(status=42)
library(ggplot2)
library(grid)
family <- if ("Arial" %in% systemfonts::system_fonts()$family) "Arial" else "sans"
th <- theme(
  axis.text.x=element_text(size=16,colour="black"),
  axis.text.y=element_text(size=16,colour="black"),
  axis.title.x=element_text(size=16,colour="black"),
  axis.title.y=element_text(size=16,colour="black"),
  plot.title=element_text(size=16,colour="black"),
  text=element_text(family=family, size=16,colour="black"),
  legend.text=element_text(size=16), legend.title=element_text(size=16),
  plot.background=element_rect(fill="white",colour=NA),
  panel.background=element_rect(fill="white",colour=NA),
  axis.line=element_line(colour="black",linewidth=0.8),
  title=element_text(face="bold"),
  axis.ticks.length.x=unit(.2,"cm"), axis.ticks.length.y=unit(.2,"cm"),
  axis.ticks=element_line(linewidth=.8), strip.text=element_text(size=16)
)
cfg <- jsonlite::read_json("plate.json", simplifyVector=FALSE)
nr <- length(cfg$rows)
nc <- length(cfg$rows[[1]])
rh <- 5.05
heading <- if (nzchar(cfg$heading)) .42 else 0
W <- 4*nc
H <- rh*nr+heading
ragg::agg_png("image.png",width=W,height=H,units="in",res=144,background=th$plot.background$fill)
grid.newpage()
u <- function(x) unit(x,"in")
txt <- function(str,x,y,just="centre",face="plain",col=th$text$colour,size=th$text$size) {
  grid.text(str,x=u(x),y=u(y),hjust=if(just=="left") 0 else .5,vjust=.5,
            gp=gpar(fontsize=size,fontfamily=th$text$family,fontface=face,col=col))
}
if (heading>0) txt(cfg$heading,W/2,H-.22)
for (i in seq_len(nr)) for (j in seq_len(nc)) {
  p <- cfg$rows[[i]][[j]]
  x <- (j-1)*4+.12
  y <- (nr-i+1)*rh-.45
  txt(LETTERS[(i-1)*nc+j],x,y+.21,"left",th$title$face)
  txt(p$title,x+1.88,y+.21,size=th$plot.title$size)
  img <- png::readPNG(p$file,native=TRUE)
  dims <- dim(img)
  width <- 3.76*dims[2]/max(dims)
  height <- 3.76*dims[1]/max(dims)
  x0 <- x+1.88-width/2
  y0 <- y-1.88-height/2
  grid.raster(img,x=u(x+1.88),y=u(y-1.88),width=u(width),height=u(height),interpolate=FALSE)
  if (length(p$rings)) for (r in p$rings) {
    grid.circle(u(x0+r[[1]]*width),u(y0+(1-r[[2]])*height),r=u(r[[3]]*width),
                gp=gpar(col=if(j==1)"white" else "black",fill=NA,lwd=1.6))
  }
  if (!is.null(p$bar) && height > .58 && width > 1.2) {
    bw <- p$bar$width*width
    bx <- x + 1.88 - (bw+.76)/2
    by <- y - 4.30
    grid.segments(u(bx),u(by),u(bx+bw),u(by),gp=gpar(col="black",lwd=3.2,lineend="butt"))
    txt(p$bar$text,bx+bw+.10,by,"left")
  }
  txt(p$label,x+1.88,y-3.98)
  if (!is.null(p$legend)) {
    cols <- grDevices::colorRampPalette(unlist(p$legend[[1]]))(256)
    grid.raster(matrix(cols,nrow=1),x=u(x+1.88),y=u(y-4.20),width=u(2),height=u(.065),interpolate=FALSE)
    for(k in 1:3) txt(p$legend[[2]][[k]],x+.88+k-1,y-4.42,size=th$legend.text$size)
  }
}
invisible(dev.off())
