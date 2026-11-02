import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs));
const styles = cva("ui-button", { variants: { variant: { primary: "ui-primary", outline: "ui-outline", ghost: "ui-ghost",
  danger: "ui-danger" }, size: { default: "", sm: "ui-sm", icon: "ui-icon" } },
  defaultVariants: { variant: "outline", size: "default" } });
export function Button({ asChild, variant, size, className, ...props }: React.ComponentProps<"button"> &
  VariantProps<typeof styles> & { asChild?: boolean }) {
  const Component = asChild ? Slot : "button";
  return <Component className={cn(styles({ variant, size }), className)} {...props} />;
}
